"""Paired bootstrap over pooled validation predictions (2,000 resamples).

Usage:
    python src/bootstrap.py --a preds_random.csv --b preds_fixed.csv

Each CSV holds one row per validation user with columns: user, label, prob
(pooled over the five folds, 300 users). Reports the mean difference (b - a)
in AUC and F1 with a 95% percentile interval.
"""
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='reference predictions (e.g. random window)')
    ap.add_argument('--b', required=True, help='compared predictions (e.g. fixed window)')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    A = pd.read_csv(a.a).set_index('user'); B = pd.read_csv(a.b).set_index('user')
    users = A.index.intersection(B.index)
    y = A.loc[users, 'label'].values
    pa, pb = A.loc[users, 'prob'].values, B.loc[users, 'prob'].values
    rng = np.random.default_rng(a.seed); dA, dF = [], []
    for _ in range(a.n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        dA.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
        dF.append(f1_score(y[i], pb[i] >= .5) - f1_score(y[i], pa[i] >= .5))
    for name, d in (('AUC', dA), ('F1', dF)):
        print(f'{name}: diff {np.mean(d):+.3f}  95% CI [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]')

if __name__ == '__main__':
    main()
