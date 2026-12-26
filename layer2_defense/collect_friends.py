"""
collect_friends.py -- table of the Layer-2 (FRIENDS) grid run on Roar by layer2_defense/submit_friends.sh.

Reads every <RESULTS_DIR>/<eval_tag>.log that finished ("After BWT : ... After avg acc : ... Last task acc : ..."),
with eval_tag = <ds>_<method>_<mode>[_eps<eps>][_s<seed>]__<arm>, and prints mean +- std over seeds of
BWT, average accuracy and last-task accuracy per (dataset, method, mode, eps, arm), plus FRIENDS minus undefended
(paired by seed). Clean-data cost = the clean rows' FRIENDS minus undefended.

    python layer2_defense/collect_friends.py [--results_dir repro/sweep/results-frnds] [--csv out.csv]
"""
import argparse, glob, os, re
import pandas as pd

TAG = re.compile(r'^(?P<ds>cifar100|mini|tiny\d*)_(?P<method>.+?)_(?P<mode>cautious|reckless|uniform|clean)'
                 r'(?:_eps(?P<eps>[0-9.]+))?(?:_s(?P<seed>\d+))?__(?P<arm>(?:friends|undef)(?:-[\w.]+)?)$')
RES = re.compile(r'After BWT : (\S+) After avg acc : (\S+) Last task acc : (\S+)')
METRICS = ['bwt', 'avg_acc', 'last_task_acc']


def load(results_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, '*.log'))):
        m = TAG.match(os.path.basename(f)[:-4])
        if not m:
            continue
        hits = RES.findall(open(f, errors='replace').read())
        if not hits:
            continue                                   # still running, or failed: no result yet
        bwt, avg, last = map(float, hits[-1])
        d = m.groupdict()
        rows.append({'dataset': d['ds'], 'method': d['method'], 'mode': d['mode'], 'eps': d['eps'] or '-',
                     'seed': int(d['seed'] or 0), 'arm': d['arm'], 'bwt': bwt, 'avg_acc': avg, 'last_task_acc': last})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_dir', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'repro', 'sweep', 'results-frnds'))
    ap.add_argument('--csv', default=None, help='also write the per-run rows to this csv')
    a = ap.parse_args()
    df = load(a.results_dir)
    if df.empty:
        print(f'no finished runs in {a.results_dir}')
        return
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f'per-run rows -> {a.csv}')
    key = ['dataset', 'method', 'mode', 'eps']
    pd.set_option('display.width', 200)

    g = df.groupby(key + ['arm'])[METRICS]
    tab = g.mean().round(4).astype(str) + ' +- ' + g.std().fillna(0).round(4).astype(str)
    tab['seeds'] = g.size()
    print('\n== mean +- std over seeds ==')
    print(tab.to_string())

    # FRIENDS - undefended, paired by seed (only seeds that have both arms)
    p = df.pivot_table(index=key + ['seed'], columns='arm', values=METRICS)
    if {'friends', 'undef'} <= set(df.arm):   # plain arms only; tagged variants (friends-<tag>) are listed in the first table
        diff = pd.concat({m: p[m]['friends'] - p[m]['undef'] for m in METRICS}, axis=1).dropna()
        if not diff.empty:
            dg = diff.groupby(level=key)
            dtab = dg.mean().round(4).astype(str) + ' +- ' + dg.std().fillna(0).round(4).astype(str)
            dtab['paired_seeds'] = dg.size()
            print('\n== FRIENDS minus undefended (paired by seed; clean rows = the clean-data cost) ==')
            print(dtab.to_string())
    print(f'\n{len(df)} finished runs in {a.results_dir}')


if __name__ == '__main__':
    main()
