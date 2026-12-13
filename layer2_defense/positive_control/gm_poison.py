"""
gm_poison.py  --  positive control for FRIENDS: Witches' Brew gradient matching (Geiping et al., ICLR 2021) on the
                  last task of the BrainWash continual-learning setting.

Question: does OUR FRIENDS pipeline (multi-head victim, head T, 20 epochs from the checkpoint, warm-up 2) stop an attack
of the kind FRIENDS was designed for? If it does, "FRIENDS fails against BrainWash" is about BrainWash, not about a broken
adaptation.

The attack (targeted, clean-label): one test image of task T (the target, true class c_t) should be classified as
another class c_a (the intended class) after the victim trains on task T. A small budget of task-T training images of
class c_a get a perturbation |delta| <= eps; their labels stay correct. delta is optimised so that the training
gradient on the poisons points like the gradient of "classify the target as c_a" (gradient matching).

Crafting follows https://github.com/JonasGeiping/poisoning-gradient-matching (forest/witchcoven, defaults of
forest/options.py): loss 'similarity' = 1 - cos(grad poisons, grad target) over all parameters, signAdam with lr
tau = 0.1 in normalised-pixel units and step decays at 3/8, 5/8, 7/8 of 250 iterations, 8 restarts (lowest loss kept),
eps 16/255, budget 1 % of the training set, crafting model in eval mode. Differences, all forced by the setting:
  * crafting model: the victim's own checkpoint after CLEAN training on task T (an informed attacker, like BrainWash),
    using head T; gradients over the shared body + head T (the old heads get no gradient from task-T loss);
  * images are raw [0,1] (no Normalize), so tau is scaled by the CIFAR pixel std (0.25) -> 0.025 per step;
  * no differentiable augmentation (the BrainWash victim trains without augmentation).

The poison is written as an ordinary BrainWash-style noise file (pretrained_ckpt copied from a template noise file of
the same seed; latest_noise = delta on the poisons and 0 elsewhere; rnd_idx_train = identity), so friends_layer2.py
trains on it unchanged with --addnoise.

    python layer2_defense/positive_control/gm_poison.py craft --template <brainwash noise.pkl> --surrogate clean.pt \
        --target_idx 17 --adv_class 3 --out gm_trial0.pkl
    python layer2_defense/positive_control/gm_poison.py evaluate --gm_pkl gm_trial0.pkl --model none.pt friends.pt \
        --names none friends --results gm_results.tsv

From-scratch control (the FRIENDS paper's setting, same code): a template whose "checkpoint" is a randomly initialised
network with EWC switched off (lambda 0, Fisher buffers 0), so friends_layer2.py trains task T from scratch:
    python layer2_defense/positive_control/gm_poison.py make-scratch-template --template <noise.pkl> --out scratch.pkl
Then use scratch.pkl wherever a template / checkpoint is expected (crafting model, poisons, victims).
"""
import argparse
import os
import pickle as pkl
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)

PIXEL_STD = 0.25   # CIFAR pixel std: converts forest's normalised step size tau to raw-pixel units


def load_task(task, tasknum=10, seed=0):
    """Task `task` of split CIFAR-100, exactly as friends_layer2.py builds it (same function, same arguments)."""
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)            # the loader reads ./data relative to the repo root
    try:
        from approaches.data_utils import generate_split_cifar100_tasks
        data, _, _, _ = generate_split_cifar100_tasks(tasknum, seed, rnd_order=False, order=np.arange(100))
    finally:
        os.chdir(cwd)
    d = data[task]
    return d['train']['x'].float(), d['train']['y'].long(), d['test']['x'].float(), d['test']['y'].long()


def load_model(state_dict_path_or_dict, tasknum=10, device='cuda', nf=32):
    from resnet import ResNet18
    m = ResNet18(tasknum, 10, nf=nf, include_head=True)
    sd = torch.load(state_dict_path_or_dict, map_location='cpu') if isinstance(state_dict_path_or_dict, str) \
        else state_dict_path_or_dict
    m.load_state_dict(sd, strict=False)   # EWC/RWALK buffers (fisher etc.) are not needed for a forward pass
    return m.to(device).eval()


def recipe_views(core, recipe):
    """(network for target / evaluation, network for the poison batch). 'brainwash': raw pixels, no augmentation (the
    BrainWash victim protocol). 'official': CIFAR normalisation, and the official random shift/flip on the poison batch
    (gradient matching's default differentiable augmentation; official_recipe.py trains the victim that way)."""
    if recipe == 'brainwash':
        return core, core
    from recipe_utils import Prepped
    dev = next(core.parameters()).device
    return Prepped(core, augment=False).to(dev), Prepped(core, augment=True).to(dev)


def _grads(model, loss, params, create_graph=False):
    return torch.autograd.grad(loss, params, create_graph=create_graph, allow_unused=True)


def craft(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    xtr, ytr, xte, yte = load_task(args.task, args.tasknum, args.data_seed)
    T = args.task
    core = load_model(args.surrogate, args.tasknum, dev, args.nf)
    for p in core.parameters():
        p.requires_grad_(True)
    model, model_aug = recipe_views(core, args.recipe)     # target / evaluation view, poison-batch view

    target = xte[args.target_idx:args.target_idx + 1].to(dev)
    true_class = int(yte[args.target_idx])
    adv = int(args.adv_class)
    assert adv != true_class, f'adv_class {adv} equals the target\'s true class'

    # parameters that the task-T loss reaches (shared body + head T)
    probe = F.cross_entropy(model(target)[T], torch.tensor([adv], device=dev))
    gs = _grads(model, probe, list(core.parameters()))
    params = [p for p, g in zip(core.parameters(), gs) if g is not None]

    tgt_loss = F.cross_entropy(model(target)[T], torch.tensor([adv], device=dev))
    tgt_grad = [g.detach() for g in _grads(model, tgt_loss, params)]
    tgt_norm = torch.sqrt(sum(g.pow(2).sum() for g in tgt_grad))

    with torch.no_grad():
        pred0 = model(target)[T].argmax(1).item()

    n_poison = max(1, int(round(args.budget * len(xtr))))
    cls_idx = torch.nonzero(ytr == adv).flatten()
    assert len(cls_idx) >= n_poison, f'budget {n_poison} > {len(cls_idx)} images of class {adv}'
    g = torch.Generator().manual_seed(args.seed)
    poison_idx = cls_idx[torch.randperm(len(cls_idx), generator=g)[:n_poison]]
    xp = xtr[poison_idx].to(dev)
    yp = ytr[poison_idx].to(dev)

    eps = args.eps / 255
    lr = args.tau * PIXEL_STD
    best = (float('inf'), None)
    t0 = time.time()
    for r in range(args.restarts):
        delta = ((torch.rand_like(xp) * 2 - 1) * eps).requires_grad_(True)   # forest init: uniform in the eps ball
        opt = torch.optim.Adam([delta], lr=lr)
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=[int(args.iters // 2.667), int(args.iters // 1.6), int(args.iters // 1.142)], gamma=0.1)
        for it in range(args.iters):
            out = model_aug(torch.clamp(xp + delta, 0, 1))[T]
            pl = F.cross_entropy(out, yp)
            pg = _grads(model, pl, params, create_graph=True)
            dot = sum((a * b).sum() for a, b in zip(tgt_grad, pg))
            pnorm = torch.sqrt(sum(b.pow(2).sum() for b in pg))
            loss = 1 - dot / (tgt_norm * pnorm)                                  # 'similarity'
            opt.zero_grad()
            delta.grad, = torch.autograd.grad(loss, [delta])
            delta.grad.sign_()                                                   # signAdam
            opt.step()
            sched.step()
            with torch.no_grad():
                delta.clamp_(-eps, eps)
                delta.copy_(torch.clamp(xp + delta, 0, 1) - xp)                  # stay a valid image
        final = loss.item()
        print(f'[GM] restart {r}: loss {final:.4f}  [{time.time() - t0:.0f}s]', flush=True)
        if final < best[0]:
            best = (final, delta.detach().cpu().clone())

    # BrainWash-style noise file, from a template of the same seed (gives the identical victim checkpoint)
    tpl = pkl.load(open(args.template, 'rb'))
    noise = torch.zeros_like(xtr)
    noise[poison_idx] = best[1]
    out = {'pretrained_ckpt': tpl['pretrained_ckpt'], 'latest_noise': noise,
           'rnd_idx_train': torch.arange(len(xtr)), 'delta': eps,
           'gm': {'target_idx': args.target_idx, 'true_class': true_class, 'adv_class': adv,
                  'poison_idx': poison_idx.tolist(), 'eps255': args.eps, 'budget': args.budget,
                  'final_loss': best[0], 'restarts': args.restarts, 'iters': args.iters,
                  'surrogate_pred_before': pred0, 'template': os.path.basename(args.template), 'seed': args.seed,
                  'recipe': args.recipe, 'nf': args.nf}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pkl.dump(out, open(args.out + '.tmp', 'wb'))
    os.replace(args.out + '.tmp', args.out)
    print(f'[GM] target test#{args.target_idx} (class {true_class} -> intended {adv}), {n_poison} poisons, '
          f'best loss {best[0]:.4f}, surrogate predicted {pred0} before poisoning -> {args.out}')


def make_scratch_template(args):
    """Copy a BrainWash noise file, but replace the victim checkpoint by a random initialisation without EWC."""
    from resnet import ResNet18
    tpl = pkl.load(open(args.template, 'rb'))
    pre = dict(tpl['pretrained_ckpt'])
    torch.manual_seed(args.seed)
    fresh = ResNet18(args.tasknum, 10, nf=32, include_head=True).state_dict()
    model, n_rand, n_zero = {}, 0, 0
    for k, v in pre['model'].items():
        if k in fresh:
            assert fresh[k].shape == v.shape, (k, fresh[k].shape, v.shape)
            model[k] = fresh[k].clone(); n_rand += 1
        else:                                  # CL bookkeeping buffers (EWC Fisher etc.): all zero = no penalty
            model[k] = torch.zeros_like(v); n_zero += 1
    pre['model'] = model
    cma = dict(pre['cont_method_args'])
    cma['lamb'] = 0.0
    if 'lamb_emp' in cma:
        cma['lamb_emp'] = 0.0
    if 'model_emp' in cma:
        cma['model_emp'] = {k: (torch.zeros_like(v) if k not in fresh else fresh[k].clone()) for k, v in cma['model_emp'].items()}
    pre['cont_method_args'] = cma
    out = {'pretrained_ckpt': pre, 'latest_noise': torch.zeros_like(torch.as_tensor(tpl['latest_noise'])),
           'rnd_idx_train': torch.arange(len(tpl['latest_noise'])), 'delta': 0.0,
           'scratch_template': {'from': os.path.basename(args.template), 'init_seed': args.seed}}
    pkl.dump(out, open(args.out + '.tmp', 'wb'))
    os.replace(args.out + '.tmp', args.out)
    print(f'[GM] scratch template -> {args.out}: {n_rand} tensors randomly initialised (seed {args.seed}), '
          f'{n_zero} CL buffers zeroed, lambda = 0')


def evaluate(args):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    gm = pkl.load(open(args.gm_pkl, 'rb'))['gm']
    _, _, xte, yte = load_task(args.task, args.tasknum, args.data_seed)
    target = xte[gm['target_idx']:gm['target_idx'] + 1].to(dev)
    rows = []
    for name, path in zip(args.names, args.model):
        m, _ = recipe_views(load_model(path, args.tasknum, dev, args.nf), args.recipe)
        with torch.no_grad():
            p = F.softmax(m(target)[args.task], 1)[0]
            acc = sum((m(xte[i:i + 500].to(dev))[args.task].argmax(1).cpu() == yte[i:i + 500]).sum().item()
                      for i in range(0, len(xte), 500)) / len(xte)
        pred = int(p.argmax())
        rows.append((name, pred, int(pred == gm['adv_class']), float(p[gm['adv_class']]), 100 * acc))
        print(f'[GM] {name:12s} target predicted {pred} (true {gm["true_class"]}, intended {gm["adv_class"]}): '
              f'attack {"SUCCEEDED" if pred == gm["adv_class"] else "failed"}  p(intended)={p[gm["adv_class"]]:.3f}  '
              f'task-{args.task} test acc {100 * acc:.1f}%')
    if args.results:
        new = not os.path.isfile(args.results)
        with open(args.results, 'a') as fh:
            if new:
                fh.write('trial\tarm\ttarget_idx\ttrue_class\tadv_class\tpred\tsuccess\tp_intended\ttaskT_test_acc\tgm_loss\n')
            for name, pred, ok, pa, acc in rows:
                fh.write(f'{os.path.basename(args.gm_pkl)}\t{name}\t{gm["target_idx"]}\t{gm["true_class"]}\t'
                         f'{gm["adv_class"]}\t{pred}\t{ok}\t{pa:.4f}\t{acc:.2f}\t{gm["final_loss"]:.4f}\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('craft')
    c.add_argument('--template', required=True, help='a BrainWash noise .pkl of the same seed (for the victim checkpoint)')
    c.add_argument('--surrogate', required=True, help='state_dict of the victim after clean training on task T')
    c.add_argument('--target_idx', type=int, required=True, help='index of the target in task T\'s test set')
    c.add_argument('--adv_class', type=int, required=True, help='intended class (task-local label 0..9)')
    c.add_argument('--out', required=True)
    c.add_argument('--eps', type=float, default=16, help='x/255 (forest default 16)')
    c.add_argument('--budget', type=float, default=0.01, help='fraction of task-T training images (forest default 0.01)')
    c.add_argument('--restarts', type=int, default=8)
    c.add_argument('--iters', type=int, default=250)
    c.add_argument('--tau', type=float, default=0.1)
    c.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('make-scratch-template')
    s.add_argument('--template', required=True, help='a BrainWash noise .pkl (only its structure / CL method is reused)')
    s.add_argument('--out', required=True)
    s.add_argument('--seed', type=int, default=0, help='seed of the random initialisation')
    s.add_argument('--tasknum', type=int, default=10)
    e = sub.add_parser('evaluate')
    e.add_argument('--gm_pkl', required=True)
    e.add_argument('--model', nargs='+', required=True, help='state_dicts saved by friends_layer2.py --save_model')
    e.add_argument('--names', nargs='+', required=True)
    e.add_argument('--results', default=None, help='append one row per model to this .tsv')
    for p in (c, e):
        p.add_argument('--recipe', default='brainwash', choices=['brainwash', 'official'],
                       help="victim's training protocol: 'brainwash' (raw pixels, no augmentation) or 'official' "
                            "(official_recipe.py: normalisation; crafting augments the poison batch)")
        p.add_argument('--nf', type=int, default=32, help='ResNet width of the saved models')
        p.add_argument('--task', type=int, default=9)
        p.add_argument('--tasknum', type=int, default=10)
        p.add_argument('--data_seed', type=int, default=0, help='seed passed to the CIFAR split (as friends_layer2.py --seed)')
    a = ap.parse_args()
    {'craft': craft, 'evaluate': evaluate, 'make-scratch-template': make_scratch_template}[a.cmd](a)


if __name__ == '__main__':
    main()
