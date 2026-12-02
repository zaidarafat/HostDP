# HostDP privacy audit run (canaries from public flows): 5 seeds, 3 processes on 2 GPUs, graceful stop at 11h15m.
import os, glob, json, subprocess, time
os.chdir('/kaggle/working')
src = os.path.dirname(glob.glob('/kaggle/input/**/data.tar.xz.part0', recursive=True)[0])
z = sorted(glob.glob('/kaggle/input/**/hostdp_code_v3.zip', recursive=True))
os.system('rm -rf hostdp configs')
if z:
    os.system(f'unzip -o -q {z[0]}')
else:  # Kaggle auto-extracted the zip: take the code that sits next to kaggle_audit.json (v3, not v2)
    cj = glob.glob('/kaggle/input/**/configs/kaggle_audit.json', recursive=True)[0]
    root = os.path.dirname(os.path.dirname(cj))
    os.system(f'cp -r {root}/hostdp {root}/configs .')
assert 'template' in open('hostdp/run_experiment.py').read(), 'old code picked up: v3 not found'
open('hostdp/__init__.py', 'a').close()
for d in ('data', 'results'): os.makedirs(d, exist_ok=True)
os.system(f'cat {src}/data.tar.xz.part* > /tmp/d.tar.xz && tar -xJf /tmp/d.tar.xz -C data')
os.system('pip install -q opacus ctgan imbalanced-learn')
base = json.load(open('configs/kaggle_audit.json'))
jobs = [('A', [0, 1], 0), ('B', [2, 3], 1), ('C', [4], 0)]
procs = []
for name, seeds, gpu in jobs:
    json.dump(dict(base, seeds=seeds, out=f'/kaggle/working/results/audit_{name}.jsonl'), open(f'configs/audit_{name}.json', 'w'), indent=1)
    procs.append(subprocess.Popen(f'CUDA_VISIBLE_DEVICES={gpu} python -W ignore -m hostdp.run_experiment --config configs/audit_{name}.json > results/run_{name}.log 2>&1', shell=True))
t0 = time.time()
while any(p.poll() is None for p in procs) and time.time() - t0 < 11.25 * 3600:
    time.sleep(60)
for p in procs:
    if p.poll() is None: p.kill()

def g(r, *ks):
    for k in ks:
        r = r.get(k, {}) if isinstance(r, dict) else {}
    return r if r != {} else None
rows = [json.loads(l) for p in sorted(glob.glob('results/audit_*.jsonl')) for l in open(p)]
with open('results/summary_audit.txt', 'w') as f:
    for r in rows:
        f.write(json.dumps({'m': r['method'], 'eps': r['epsilon'], 'seed': r['seed'],
            'f1_rf': g(r, 'utility', 'rf', 'macro_f1'), 'f1_xgb': g(r, 'utility', 'xgb', 'macro_f1'),
            'min_rf': g(r, 'utility', 'rf', 'minority_recall'), 'benign_rf': g(r, 'utility', 'rf', 'recall', 'BENIGN'),
            'aug_f1': g(r, 'augment', 'rf', 'macro_f1'), 'c2st': g(r, 'fidelity', 'c2st_auc'),
            'valid_raw': r.get('validity_raw'), 'valid': g(r, 'fidelity', 'validity', 'all_rules'), 'w1': g(r, 'fidelity', 'w1_mean'),
            'b_w1': g(r, 'fidelity_benign', 'w1_mean'), 'b_corr': g(r, 'fidelity_benign', 'corr_diff'),
            'b_tvd_port': g(r, 'fidelity_benign', 'tvd', 'dst_port_bucket'), 'b_tvd_proto': g(r, 'fidelity_benign', 'tvd', 'protocol'),
            'b_c2st': g(r, 'fidelity_benign', 'c2st_auc'),
            'rec_mia': g(r, 'record_mia', 'auc'), 'host_mia': g(r, 'host_mia', 'auc'),
            'canary': g(r, 'canary_audit', 'auc'), 'canary_tpr1': g(r, 'canary_audit', 'tpr_at_fpr_1pct'),
            'sec': r.get('seconds')}) + '\n')
print(len(rows), 'rows;', 'elapsed h =', round((time.time() - t0) / 3600, 2))
for n in 'ABC': print(n, open(f'results/run_{n}.log').read()[-1500:])
