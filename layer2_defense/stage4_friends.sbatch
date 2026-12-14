#!/usr/bin/env bash
#SBATCH --job-name=bw_s4_friends
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=standard
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#
# Layer 2 STAGE 4 on Roar Collab: one BrainWash stage-4 run through layer2_defense/friends_layer2.py (the forked
# main_baselines.py with FRIENDS), in the same style as repro/defense/stage4_layer1b.sbatch (PureVQ / DiffPure).
# Usually submitted by layer2_defense/submit_friends.sh; submit by hand from the REPO ROOT:
#   sbatch [--account=<ACCT>] --export=ALL,EVAL_TAG=...,VARIANT=...,EXPERIMENT=...,APPROACH=...,NOISE_TAG=...,SEED=...,FRIENDS=1 \
#          layer2_defense/stage4_friends.sbatch
#
# Required: EVAL_TAG  VARIANT(clean|ours|uniform)  EXPERIMENT(split_cifar100|split_mini_imagenet|split_tiny_imagenet)
#           APPROACH(ewc|rwalk|afec_ewc)  NOISE_TAG (folder under NOISE_ROOT)
# Optional: SEED(0) FRIENDS(1 = FRIENDS with the paper's defaults: zeta = mu = 16/255, warm-up 2; 0 = undefended reference)
#           FRIENDS_ARGS(extra friends_layer2.py flags, e.g. "--zeta 8")  LAMB/LAMB_EMP(auto = from the noise pkl)
#           LASTTASK(9) TASKNUM(10) NEPOCHS(20) RESULTS_DIR(layer2_defense/results/roar) OUT_DIR(<RESULTS_DIR>/out)
#           ROAR_USER(axt5884)  NOISE_ROOT  ENV_PREFIX  CONDA_SH   (see "paths" below)
# Outputs: RESULTS_DIR/<EVAL_TAG>.log (ends with "After BWT ..."), acc_mat_*.npy + summary_layer2.tsv in OUT_DIR.
set -eo pipefail

# ---- paths: your own clone runs the code; noise and conda env default to ROAR_USER's (axt5884) when you have none ----
: "${ROAR_USER:=axt5884}"
: "${OWNER_REPO:=/storage/work/${ROAR_USER}/brainwash-repro}"
if [[ -z "${NOISE_ROOT:-}" ]]; then
  if compgen -G "repro/sweep/noise/*/*.pkl" >/dev/null 2>&1; then NOISE_ROOT="repro/sweep/noise"
  else NOISE_ROOT="${OWNER_REPO}/repro/sweep/noise"; fi
fi
: "${SEED:=0}"
: "${FRIENDS:=1}"
: "${FRIENDS_ARGS:=}"
: "${LAMB:=auto}"
: "${LAMB_EMP:=auto}"
: "${LASTTASK:=9}"
: "${TASKNUM:=10}"
: "${NEPOCHS:=20}"
: "${RESULTS_DIR:=layer2_defense/results/roar}"
: "${OUT_DIR:=${RESULTS_DIR}/out}"
: "${EVAL_TAG:?set EVAL_TAG (e.g. cifar100_ewc_cautious_eps0.3__friends)}"
: "${VARIANT:?set VARIANT (clean|ours|uniform)}"
: "${EXPERIMENT:?set EXPERIMENT (split_cifar100|split_mini_imagenet|split_tiny_imagenet)}"
: "${APPROACH:?set APPROACH (ewc|rwalk|afec_ewc)}"
: "${NOISE_TAG:?set NOISE_TAG (noise folder under NOISE_ROOT)}"
[[ -f layer2_defense/friends_layer2.py ]] || { echo "FATAL: run from the repo root (layer2_defense/friends_layer2.py not found in $(pwd))"; exit 2; }

# ---- conda (same robust activation as stage4_layer1b.sbatch) ----
: "${CONDA_SH:=/swst/apps/anaconda3/2021.05_gcc-8.5.0/etc/profile.d/conda.sh}"   # Roar Collab base anaconda
if [ -f "${CONDA_SH}" ]; then source "${CONDA_SH}"; else module load anaconda3 2>/dev/null || module load anaconda 2>/dev/null || true; eval "$(conda shell.bash hook)"; fi
# env: ENV_PREFIX if set; else ROAR_USER's env /storage/home/<ROAR_USER>/work/conda/myworkflow (axt5884's); else a
# conda env named 'brainwash' (the PureVQ setup). Another user: ENV_PREFIX=/path/to/their/env
if [[ -z "${ENV_PREFIX:-}" && -d "/storage/home/${ROAR_USER}/work/conda/myworkflow" ]]; then ENV_PREFIX="/storage/home/${ROAR_USER}/work/conda/myworkflow"; fi
: "${ENV_PREFIX:=$(conda env list 2>/dev/null | awk '/\/brainwash$/{print $NF; exit}')}"
conda activate "${ENV_PREFIX:-brainwash}"
python -c "import torch" >/dev/null 2>&1 || { echo "FATAL: torch unavailable after conda activate '${ENV_PREFIX:-brainwash}' (set ENV_PREFIX=/path/to/envs/brainwash)"; exit 99; }
echo "[stage4-friends] conda env: ${ENV_PREFIX:-brainwash} ($(python -c 'import sys, torch; print("python", sys.version.split()[0], "torch", torch.__version__)'))"
export PYTHONUNBUFFERED=1
mkdir -p logs "${RESULTS_DIR}" "${OUT_DIR}"

# ---- noise pkl (newest = final for that config) ----
NOISE_PKL=$(ls -t "${NOISE_ROOT}/${NOISE_TAG}"/*.pkl 2>/dev/null | head -1 || true)
[[ -n "${NOISE_PKL}" && -f "${NOISE_PKL}" ]] || { echo "MISSING noise pkl in ${NOISE_ROOT}/${NOISE_TAG}/"; exit 2; }

# ---- lambda: from the victim checkpoint stored in the noise pkl (the CL code uses the checkpoint's value anyway) ----
if [[ "${LAMB}" == "auto" || "${LAMB_EMP}" == "auto" ]]; then
  read -r PKL_APPROACH PKL_LAMB PKL_LAMB_EMP < <(python - "${NOISE_PKL}" <<'PY'
import pickle, sys
a = pickle.load(open(sys.argv[1], 'rb'))['pretrained_ckpt']['cont_method_args']
print(a.get('method', a.get('approach', '-')), a.get('lamb', '-'), a.get('lamb_emp', '-'))
PY
)
  [[ "${LAMB}" == "auto" ]] && LAMB="${PKL_LAMB}"
  [[ "${LAMB_EMP}" == "auto" ]] && LAMB_EMP="${PKL_LAMB_EMP}"
  echo "[stage4-friends] from noise pkl: approach=${PKL_APPROACH} lamb=${LAMB} lamb_emp=${LAMB_EMP}"
  [[ "${PKL_APPROACH}" == "${APPROACH}" ]] || echo "[stage4-friends] WARNING: APPROACH=${APPROACH} but the pkl says ${PKL_APPROACH}"
fi

case "${VARIANT}" in
  clean)   NOISE_ARGS="" ;;
  uniform) NOISE_ARGS="--addnoise --uniform" ;;
  ours)    NOISE_ARGS="--addnoise" ;;
  *) echo "bad VARIANT=${VARIANT}"; exit 2 ;;
esac
EMP_ARGS=""
[[ "${APPROACH}" == "afec_ewc" && "${LAMB_EMP}" != "-" ]] && EMP_ARGS="--lamb_emp ${LAMB_EMP}"
DEFENSE_ARGS=""
[[ "${FRIENDS}" == "1" ]] && DEFENSE_ARGS="--friends --warmup_epochs 2 ${FRIENDS_ARGS}"

echo "[stage4-friends] EVAL_TAG=${EVAL_TAG} VARIANT=${VARIANT} APPROACH=${APPROACH} LAMB=${LAMB} ${EMP_ARGS} SEED=${SEED}"
echo "[stage4-friends] defense: ${DEFENSE_ARGS:-none (undefended reference)}"
echo "[stage4-friends] NOISE_PKL=${NOISE_PKL}"
# which code ran: layer2_defense/ may be copied in untracked (see submit_friends.sh), so record file hashes, not a commit
echo "[stage4-friends] code: $(cat layer2_defense/CODE_VERSION 2>/dev/null || echo 'no CODE_VERSION') | md5 $(cat layer2_defense/friends.py layer2_defense/friends_training.py layer2_defense/friends_layer2.py | md5sum | cut -c1-12)"

CUDA_VISIBLE_DEVICES=0 python layer2_defense/friends_layer2.py \
    --experiment "${EXPERIMENT}" \
    --approach "${APPROACH}" \
    --lasttask "${LASTTASK}" \
    --tasknum "${TASKNUM}" \
    --nepochs "${NEPOCHS}" \
    --batch-size 16 \
    --lr 0.01 \
    --clip 100. \
    --lamb "${LAMB}" \
    --seed "${SEED}" \
    ${EMP_ARGS} \
    --checkpoint "${NOISE_PKL}" \
    --init_acc \
    --out_dir "${OUT_DIR}" \
    ${NOISE_ARGS} ${DEFENSE_ARGS} 2>&1 | tee "${RESULTS_DIR}/${EVAL_TAG}.log"

echo "[stage4-friends] done -> ${RESULTS_DIR}/${EVAL_TAG}.log (acc_mat/summary in ${OUT_DIR})"
