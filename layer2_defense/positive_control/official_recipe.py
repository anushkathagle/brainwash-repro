"""
official_recipe.py  --  train task T of split CIFAR-100 FROM SCRATCH with the official FRIENDS training recipe, with or
                        without FRIENDS, on clean or gradient-matching-poisoned data.

Purpose: the last step of the positive control. Under the BrainWash victim protocol (no augmentation, plain SGD lr 0.01,
batch 16, constant lr) FRIENDS was only partial even from scratch. This script keeps OUR data, OUR network and OUR
FRIENDS code (layer2_defense/friends.py) but trains exactly as the official code does, so the remaining difference is
the training recipe:

  official friendly-noise main.py defaults            here
  ------------------------------------------------    ---------------------------------------------------------
  SGD lr 0.1, momentum 0.9, Nesterov                  same
  weight decay 5e-4, not on params named bias / bn     same rule
  batch 128, 40 epochs                                 same
  MultiStepLR at epochs // 2.667, // 1.6, // 1.142     same (14, 25, 35 for 40 epochs), gamma 0.1
  Normalize + RandomTransform (shift 8, flip)          same (recipe_utils.Prepped), after the noise
  friendly noise at --friendly_begin_epoch (README: 5) same epoch 5; 30 steps, lr 100, lambda 1, cap 16/255, KL,
                                                       computed on non-augmented inputs, model in eval mode
  Bernoulli noise --noise_eps 8, NOT clipped to [0,1]  same (+-8/255, unclipped), fresh every batch
  noise order: clamp(x + eta, 0, 1) -> + r -> Normalize -> augment   same
  ResNet-18 width 64, one head                         ours: ResNet-18 width --nf (32 = BrainWash victims), head T

Poisons are BrainWash-style noise files from gm_poison.py (latest_noise on the poisons, rnd_idx_train = identity);
craft them against this recipe with `gm_poison.py craft --recipe official`.

    python layer2_defense/positive_control/official_recipe.py --save_model clean.pt                       # clean victim
    python layer2_defense/positive_control/official_recipe.py --gm_pkl gm.pkl --save_model none.pt        # poisoned
    python layer2_defense/positive_control/official_recipe.py --gm_pkl gm.pkl --friends --save_model fr.pt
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
L2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(L2))
sys.path.insert(0, L2)
sys.path.insert(0, HERE)

from recipe_utils import Prepped, build_core          # noqa: E402
import gm_poison as G                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gm_pkl', default=None, help='poisoned task data (gm_poison.py); omit for the clean victim')
    ap.add_argument('--friends', action='store_true', help='FRIENDS (friendly + Bernoulli noise), official settings')
    ap.add_argument('--save_model', required=True, help='where to save the trained network (state_dict of the core)')
    ap.add_argument('--task', type=int, default=9)
    ap.add_argument('--tasknum', type=int, default=10)
    ap.add_argument('--nf', type=int, default=32, help='ResNet width (32 = BrainWash victims, 64 = standard ResNet-18)')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--wdecay', type=float, default=5e-4)
    ap.add_argument('--no_augment', action='store_true')
    ap.add_argument('--zeta', type=float, default=16, help='friendly-noise cap, x/255 (official --friendly_clamp 16)')
    ap.add_argument('--mu_rand', type=float, default=8, help='Bernoulli noise size, x/255 (official --noise_eps 8)')
    ap.add_argument('--friendly_begin_epoch', type=int, default=5)
    ap.add_argument('--friendly_epochs', type=int, default=30)
    ap.add_argument('--friendly_lr', type=float, default=100.)
    ap.add_argument('--friendly_lambda', type=float, default=1.)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data_seed', type=int, default=0)
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    T = a.task
    xtr, ytr, xte, yte = G.load_task(T, a.tasknum, a.data_seed)
    target = None
    if a.gm_pkl:
        d = pkl.load(open(a.gm_pkl, 'rb'))
        noise = torch.as_tensor(d['latest_noise']).float()
        prm = torch.as_tensor(d['rnd_idx_train']).long()
        xtr, ytr = xtr[prm], ytr[prm]
        xtr = torch.clamp(xtr + noise, 0, 1)                       # as friends_layer2.py --addnoise
        gm = d.get('gm')
        if gm is not None:
            target = (gm['target_idx'], gm['true_class'], gm['adv_class'])
        print(f'[OR] poisoned task data from {os.path.basename(a.gm_pkl)}: '
              f'{int((noise.flatten(1).abs().amax(1) > 0).sum())} perturbed images')
    xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)

    core = build_core(a.nf, a.tasknum).to(dev)
    net_train = Prepped(core, augment=not a.no_augment).to(dev)   # training batches: normalize + augment
    net_eval = Prepped(core, augment=False).to(dev)               # eval, friendly noise, target

    no_decay = ['bias', 'bn']                                     # official rule (by parameter name)
    groups = [{'params': [p for n, p in core.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': a.wdecay},
              {'params': [p for n, p in core.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}]
    opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True)
    steps = [a.epochs // 2.667, a.epochs // 1.6, a.epochs // 1.142]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, steps)
    print(f'[OR] recipe: SGD lr {a.lr} Nesterov, wd {a.wdecay}, batch {a.batch_size}, {a.epochs} epochs, lr steps {steps}, '
          f'augment {not a.no_augment}, ResNet-18 nf={a.nf}, '
          + (f'FRIENDS: zeta {a.zeta}/255 from epoch {a.friendly_begin_epoch}, Bernoulli {a.mu_rand}/255 unclipped'
             if a.friends else 'no defense'))

    eta = torch.zeros_like(xtr)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    n = len(xtr)
    t0 = time.time()
    for epoch in range(a.epochs):
        core.train()
        if a.friends and epoch == a.friendly_begin_epoch:
            from friends import generate_friendly_noise
            e = generate_friendly_noise(net_eval, xtr, task=T, target='head', loss_fn='KL',
                                        friendly_epochs=a.friendly_epochs, lam=a.friendly_lambda,
                                        friendly_lr=a.friendly_lr, clamp=a.zeta / 255, batch_size=a.batch_size, device=dev)
            eta = e.to(dev)
            core.train()
            print(f'[OR] friendly noise at epoch {epoch}: mean|eta|/zeta={eta.abs().mean().item() / (a.zeta / 255):.3f}  '
                  f'at-cap={100 * (eta.abs() >= 0.99 * a.zeta / 255).float().mean().item():.1f}%')
        perm = torch.randperm(n, device=dev)
        tot = 0.
        for i in range(0, n, a.batch_size):
            b = perm[i:i + a.batch_size]
            x = torch.clamp(xtr[b] + eta[b], 0, 1)                     # friendly noise (0 before it exists)
            if a.friends:                                              # Bernoulli +-mu, fresh, unclipped (official)
                r = (torch.rand(x.shape, generator=gen, device=dev) > 0.5).float() * 2 - 1
                x = x + r * (a.mu_rand / 255)
            loss = F.cross_entropy(net_train(x)[T], ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            core.eval()
            with torch.no_grad():
                acc = (net_eval(xte)[T].argmax(1) == yte).float().mean().item()
            print(f'[OR] epoch {epoch}: train loss {tot / n:.3f}  task-{T} test acc {100 * acc:.1f}%  [{time.time() - t0:.0f}s]',
                  flush=True)

    core.eval()
    with torch.no_grad():
        acc = (net_eval(xte)[T].argmax(1) == yte).float().mean().item()
        msg = f'[OR] final task-{T} test acc {100 * acc:.1f}%'
        if target is not None:
            p = F.softmax(net_eval(xte[target[0]:target[0] + 1])[T], 1)[0]
            msg += (f'; target predicted {int(p.argmax())} (true {target[1]}, intended {target[2]}), '
                    f'p(intended)={p[target[2]]:.3f}')
    print(msg)
    os.makedirs(os.path.dirname(os.path.abspath(a.save_model)), exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in core.state_dict().items()}, a.save_model)
    print(f'[OR] saved trained model -> {a.save_model}')


if __name__ == '__main__':
    main()
