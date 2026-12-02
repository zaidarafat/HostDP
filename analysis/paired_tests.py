"""Paired Wilcoxon tests reported in the paper (run from the repository root)."""
import json, pandas as pd
from scipy.stats import wilcoxon
def load(p): d = pd.DataFrame([json.loads(l) for l in open(p)]); return d[d.eps.notna()]
def pair(d, a, b, metric, eps=None):
    x = d[d.m == a].set_index(['seed', 'eps'])[metric]; y = d[d.m == b].set_index(['seed', 'eps'])[metric]
    j = pd.concat([x.rename('a'), y.rename('b')], axis=1).dropna()
    if eps: j = j[j.index.get_level_values('eps').isin(eps)]
    df = j.a - j.b
    print(f'{a} - {b} | {metric:12s} | n={len(df):2d} | mean {df.mean():+.3f} | sd {df.std():.3f} | p={wilcoxon(df).pvalue:.2g}')
F = load('results/main_run/summary_final.txt'); A = load('results/replication_run/summary_audit.txt')
print('== Main run')
for m in ['f1_rf', 'f1_xgb', 'min_rf', 'benign_rf', 'b_w1', 'b_corr']: pair(F, 'hybrid_tree', 'dpctgan_record', m)
for m in ['f1_rf', 'min_rf', 'benign_rf', 'b_w1', 'b_corr', 'b_tvd_port', 'b_tvd_proto']: pair(F, 'hybrid_tree', 'hybrid_public', m)
for m in ['f1_rf', 'min_rf', 'benign_rf', 'b_w1']: pair(F, 'hybrid', 'hybrid_tree', m, [1.0, 4.0])
print('== Replication run (corrected canary audit)')
for m in ['f1_rf', 'f1_xgb', 'min_rf', 'benign_rf', 'b_w1', 'b_corr', 'canary']: pair(A, 'hybrid_tree', 'dpctgan_record', m)
