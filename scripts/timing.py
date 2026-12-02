import sys, time, json; sys.path.insert(0,'.')
import pandas as pd, torch
torch.set_num_threads(4)
from hostdp.data import load_flows, HostPolicy, time_split, host_split, label_family
from hostdp.marginal import HostDPTree
from hostdp.synthesizer import Config, HostDPCTGAN
priv = load_flows('data/cicids2018/s_*.csv', HostPolicy(internal_nets=['172.31.0.0/16']))
pub = load_flows('data/cicids2017/p17_*.csv', None); pub_b = pub[pub.label.map(label_family)=='Benign']
tr,te = time_split(priv); b=tr[tr.label=='BENIGN']; mb,_=host_split(b,0.3,0)
att = tr[tr.label!='BENIGN'].sample(frac=1,random_state=0).groupby('label',group_keys=False).head(3000)
classes=sorted(tr.label.unique()); attc=[c for c in classes if c!='BENIGN']
def rec(name, f):
    t=time.time(); m=f(); t1=time.time()-t; t=time.time(); m.sample(60000); t2=time.time()-t
    print(json.dumps({'gen':name,'fit_s':round(t1,1),'sample60k_s':round(t2,1)}),flush=True)
M=dict(lr_d=5e-4,lr_g=5e-4,device='cpu',verbose=False,pretrain_epochs=30)
rec('HostDP-Tree (benign, eps=1)', lambda: HostDPTree(epsilon=1.0,flows_per_host=32,n_bins=6,prior=0.5).fit(mb,pub_b))
rec('Attack DP-CTGAN record (eps=1)', lambda: HostDPCTGAN(Config(privacy='record',epsilon=1.0,groups_per_batch=256,epochs=30,**M)).fit(att,pub,classes=attc))
rec('HostDP-CTGAN benign (eps=1)', lambda: HostDPCTGAN(Config(privacy='host',epsilon=1.0,flows_per_host=32,groups_per_batch=32,epochs=100,**M)).fit(mb,pub_b,classes=['BENIGN']))
rec('DP-CTGAN record all classes (eps=1)', lambda: HostDPCTGAN(Config(privacy='record',epsilon=1.0,groups_per_batch=512,epochs=10,**M)).fit(pd.concat([mb,att]),pub,classes=classes))
