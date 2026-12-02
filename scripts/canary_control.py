import sys, json; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from hostdp.data import load_flows, HostPolicy, time_split, host_split, label_family
from hostdp.evaluate import FeatureSpace, make_canaries, canary_audit
from hostdp.marginal import HostDPTree
from hostdp.repair import repair
priv = load_flows('data/cicids2018/s_*.csv', HostPolicy(internal_nets=['172.31.0.0/16']))
pub = load_flows('data/cicids2017/p17_*.csv', None); pub_b = pub[pub['label'].map(label_family)=='Benign']
tr, te = time_split(priv); b = tr[tr.label=='BENIGN']
for seed in (0,1,2,3,4):
    mb,_ = host_split(b,0.3,seed); fs = FeatureSpace(mb)
    for ncan in (100,):
        can = make_canaries(pub_b.assign(label='BENIGN'), 2*ncan, 200, seed)
        ins = [f'canary-{i}' for i in range(0,2*ncan,2)]
        train = pd.concat([mb, can[can.host.isin(ins)]], ignore_index=True)
        pubsyn = pub_b.sample(30000, random_state=seed, replace=True)
        null = canary_audit(can, ins, pubsyn, fs)['auc']
        res = {}
        for eps in (0.05, 1.0, 8.0, float('inf')):
            syn = repair(HostDPTree(epsilon=eps, flows_per_host=32, n_bins=6, prior=0.5, seed=seed).fit(train, pub_b).sample(30000))
            res[eps] = round(canary_audit(can, ins, syn, fs)['auc'],3)
        # also: tree trained WITHOUT any canaries (no insertion at all) -> pure artifact check
        syn0 = repair(HostDPTree(epsilon=1.0, flows_per_host=32, n_bins=6, prior=0.5, seed=seed).fit(mb, pub_b).sample(30000))
        print(json.dumps({'seed':seed,'n_canaries':ncan,'public_null':round(null,3),'tree_no_canaries_inserted':round(canary_audit(can, ins, syn0, fs)['auc'],3),'tree_by_eps':res}), flush=True)
