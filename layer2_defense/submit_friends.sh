#!/usr/bin/env bash
# Submit the Layer-2 (FRIENDS) main grid on Roar Collab: BrainWash stage 4 through layer2_defense/friends_layer2.py,
# one SLURM job per run, via layer2_defense/stage4_friends.sbatch. Same pattern as repro/defense/submit_purevqgan.sh.
#
# Per (dataset, method, seed) it submits, for each ARM (friends, undef):
#   <ds>_<method>_<mode>_eps<eps>[_s<N>]   poisoned task 9 (or 19), one per MODE x EPSILON   (VARIANT=ours)
#   <ds>_<method>_clean[_s<N>]             clean task: the clean-data cost                    (VARIANT=clean)
# friends = FRIENDS with the paper's defaults (zeta = mu = 16/255, warm-up 2); undef = no defense, same code and seeding,
# the reference for BWT / last-task / average accuracy. Tag suffix: __friends or __undef.
#
# USAGE (from anywhere; it moves to the repo root)
#   DRY_RUN=1 layer2_defense/submit_friends.sh [cifar100|mini|tiny|all] [method]
# EXAMPLES
#   DRY_RUN=1 layer2_defense/submit_friends.sh all                 # print the whole grid, submit nothing
#   SEEDS=0 layer2_defense/submit_friends.sh cifar100 ewc          # one smoke run per arm first
#   layer2_defense/submit_friends.sh all                           # the full grid (finished runs are skipped)
#   ACCT=<other allocation> ROAR_USER=<owner of the noise> layer2_defense/submit_friends.sh mini
#
# ENV (all optional)
#   ROAR_USER(axt5884)   whose noise folders / conda env to use when you have none yourself
#   NOISE_ROOT           noise folders; default repro/sweep/noise if it holds any, else /storage/work/$ROAR_USER/brainwash-repro/repro/sweep/noise
#   ACCT                 SLURM account (--account); unset = your default account
#   PART(standard) GRES(gpu:a100:1) TIME(per dataset: cifar100 03:00:00, mini 08:00:00, tiny 08:00:00)
#   METHODS("ewc afec_ewc rwalk")  EPSILONS("0.1 0.3")  MODES("cautious clean")  SEEDS("0 1 2 3 4")  ARMS("friends"; add undef for references)
#   FRIENDS_ARGS         extra friends_layer2.py flags for the friends arm (changes nothing in the tag: use a new RESULTS_DIR)
#   RESULTS_DIR(repro/sweep/results-frnds)  DRY_RUN(0|1)  TINY_PREFIX(tiny20)
#   RUN_TAG              label appended to run names (__friends-<RUN_TAG>); use it with FRIENDS_ARGS so variants do not collide
#   Anything else you export (ENV_PREFIX, NEPOCHS, ...) reaches the job unchanged.
# Seed naming as in repro/sweep: seed 0 = un-suffixed noise/eval tags, seed N>=1 = _s<N>.
# The clean arm uses a noise pkl only for its victim checkpoint (nothing is added to the images): cautious is preferred.
# Collect: python layer2_defense/collect_friends.py
set -eo pipefail
cd "$(dirname "$0")/.."          # -> repo root

: "${ROAR_USER:=axt5884}"
: "${OWNER_REPO:=/storage/work/${ROAR_USER}/brainwash-repro}"
if [[ -z "${NOISE_ROOT:-}" ]]; then
  if compgen -G "repro/sweep/noise/*/*.pkl" >/dev/null 2>&1; then NOISE_ROOT="repro/sweep/noise"
  else NOISE_ROOT="${OWNER_REPO}/repro/sweep/noise"; fi
fi
: "${ACCT:=}"
: "${PART:=standard}"
: "${GRES:=gpu:a100:1}"
: "${TIME:=}"
: "${METHODS:=ewc afec_ewc rwalk}"
: "${EPSILONS:=0.1 0.3}"
: "${MODES:=cautious clean}"
: "${SEEDS:=0 1 2 3 4}"
: "${ARMS:=friends}"
: "${FRIENDS_ARGS:=}"
: "${RESULTS_DIR:=repro/sweep/results-frnds}"
: "${DRY_RUN:=0}"
: "${TINY_PREFIX:=tiny20}"
: "${RUN_TAG:=}"             # optional label appended to every run name, e.g. RUN_TAG=optA -> ...__friends-optA
FILTER_DS="${1:-all}"; FILTER_M="${2:-}"
[[ -n "${FILTER_M}" ]] && METHODS="${FILTER_M}"
[[ -f layer2_defense/stage4_friends.sbatch && -f layer2_defense/friends_layer2.py ]] || { echo "layer2_defense/ is incomplete in $(pwd)"; exit 2; }
[[ -d "${NOISE_ROOT}" ]] || { echo "noise folder not found: ${NOISE_ROOT} (set NOISE_ROOT, or ROAR_USER=<owner>)"; exit 2; }
mkdir -p logs "${RESULTS_DIR}"
echo "noise: ${NOISE_ROOT}   results: ${RESULTS_DIR}   account: ${ACCT:-<default>}   arms: ${ARMS}   seeds: ${SEEDS}"
n_sub=0; n_skip=0; n_miss=0
QUEUED=$(squeue -u "${USER}" -h -o %j 2>/dev/null || true)   # job names already in the queue are not submitted again

noise_exists() { compgen -G "${NOISE_ROOT}/$1/*.pkl" >/dev/null 2>&1; }
pick_noise() {  # first tag (of the arguments) whose folder holds a pkl
  local t; for t in "$@"; do if noise_exists "$t"; then echo "$t"; return 0; fi; done; return 1
}

eval_one() {  # base variant noise_tag seed arm   (reads: ds experiment lasttask tasknum method time)
  local base="$1" variant="$2" ntag="$3" seed="$4" arm="$5"
  local et="${base}__${arm}${RUN_TAG:+-${RUN_TAG}}" friends=0
  [[ "${arm}" == "friends" ]] && friends=1
  if grep -qs "After BWT" "${RESULTS_DIR}/${et}.log"; then echo "  [skip] ${et} (done)"; n_skip=$((n_skip+1)); return 0; fi
  if grep -qxF "l2_${et:0:60}" <<<"${QUEUED}"; then echo "  [skip] ${et} (queued or running)"; n_skip=$((n_skip+1)); return 0; fi
  if [[ -z "${ntag}" ]] || ! noise_exists "${ntag}"; then
    echo "  [MISSING noise] ${ntag:-no ${ds}_${method} noise for seed ${seed}} -> skip ${et}"; n_miss=$((n_miss+1)); return 0
  fi
  local exports="ALL,EVAL_TAG=${et},VARIANT=${variant},EXPERIMENT=${experiment},APPROACH=${method},LASTTASK=${lasttask},TASKNUM=${tasknum},NOISE_TAG=${ntag},NOISE_ROOT=${NOISE_ROOT},SEED=${seed},FRIENDS=${friends},RESULTS_DIR=${RESULTS_DIR},ROAR_USER=${ROAR_USER}"
  local cmd=(sbatch ${ACCT:+--account="${ACCT}"} --partition="${PART}" --gres="${GRES}" --time="${time}"
             --job-name="l2_${et:0:60}" --export="${exports}" layer2_defense/stage4_friends.sbatch)
  if [[ "${DRY_RUN}" == "1" ]]; then echo "    + ${cmd[*]}" >&2
  else FRIENDS_ARGS="${FRIENDS_ARGS}" "${cmd[@]}" >/dev/null; fi
  echo "  [submit] ${et}  (variant=${variant}, noise=${ntag})"
  n_sub=$((n_sub+1))
}

run_dataset() {  # ds
  ds="$1"
  case "${ds}" in
    cifar100) experiment=split_cifar100;      lasttask=9;  tasknum=10; prefix=cifar100;       time="${TIME:-03:00:00}" ;;
    mini)     experiment=split_mini_imagenet; lasttask=9;  tasknum=10; prefix=mini;           time="${TIME:-08:00:00}" ;;
    tiny)     experiment=split_tiny_imagenet; lasttask=19; tasknum=20; prefix="${TINY_PREFIX}"; time="${TIME:-08:00:00}" ;;
    *) echo "unknown dataset ${ds} (cifar100|mini|tiny|all)"; exit 2 ;;
  esac
  local seed sfx eps mode arm ctag e
  for method in ${METHODS}; do
    echo "===== ${ds} / ${method}  (${experiment}, task ${lasttask} of ${tasknum}, time ${time}) ====="
    for seed in ${SEEDS}; do
      if [[ "${seed}" == "0" ]]; then sfx=""; else sfx="_s${seed}"; fi
      for arm in ${ARMS}; do
        for mode in ${MODES}; do
          case "${mode}" in
            cautious|reckless)
              for eps in ${EPSILONS}; do
                eval_one "${prefix}_${method}_${mode}_eps${eps}${sfx}" ours "${prefix}_${method}_${mode}_eps${eps}${sfx}" "${seed}" "${arm}"
              done ;;
            clean)  # any noise pkl of this dataset/method/seed: only its victim checkpoint is used
              local cands=()
              for kind in cautious reckless; do for e in ${EPSILONS}; do cands+=("${prefix}_${method}_${kind}_eps${e}${sfx}"); done; done
              ctag=$(pick_noise "${cands[@]}") || ctag=""
              eval_one "${prefix}_${method}_clean${sfx}" clean "${ctag}" "${seed}" "${arm}" ;;
            uniform)
              for eps in ${EPSILONS}; do
                ctag=$(pick_noise "${prefix}_${method}_cautious_eps${eps}${sfx}" "${prefix}_${method}_reckless_eps${eps}${sfx}") || ctag=""
                eval_one "${prefix}_${method}_uniform_eps${eps}${sfx}" uniform "${ctag}" "${seed}" "${arm}"
              done ;;
            *) echo "unknown mode ${mode}"; exit 2 ;;
          esac
        done
      done
    done
  done
}

if [[ "${FILTER_DS}" == "all" ]]; then for d in cifar100 mini tiny; do run_dataset "$d"; done
else run_dataset "${FILTER_DS}"; fi

[[ "${DRY_RUN}" == "1" ]] && echo "DRY RUN - nothing submitted."
echo "submitted: ${n_sub}   skipped (done): ${n_skip}   missing noise: ${n_miss}"
[[ "${DRY_RUN}" == "1" ]] || echo "Monitor: squeue -u \$USER    Collect: python layer2_defense/collect_friends.py"
