import json, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
F=pd.DataFrame([json.loads(l) for l in open('results/main_run/summary_final.txt')])
A=pd.DataFrame([json.loads(l) for l in open('results/replication_run/summary_audit.txt')])
C={'hybrid_tree':('#1f4e79','HostDP-Tree hybrid (ours)','o'),'dpctgan_record':('#c55a11','DP-CTGAN, record-level','s'),
   'hybrid_public':('#7f7f7f','Public-proxy hybrid','^'),'hybrid':('#548235','HostDP-CTGAN hybrid','D')}
eps=[0.5,1,2,4,8]
def band(ax,m,col,df=F):
    g=df[df.m==m].groupby('eps')[col]; mu=g.mean(); sd=g.std()
    c,l,mk=C[m]; ax.plot(mu.index,mu.values,marker=mk,color=c,label=l,lw=1.4,ms=4)
    ax.fill_between(mu.index,(mu-sd).values,(mu+sd).values,color=c,alpha=.12,lw=0)
def ref(ax,v,txt,ls):
    ax.axhline(v,color='k',ls=ls,lw=.8); ax.text(8.3,v,txt,va='center',fontsize=7)
# Fig 2 utility
fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for k,(col,t) in enumerate([('f1_rf','Macro-F1 (RF)'),('min_rf','Minority-class recall (RF)'),('benign_rf','Benign recall (RF)')]):
    for m in ['hybrid_tree','dpctgan_record','hybrid_public']: band(ax[k],m,col)
    r=F[F.m=='real'][col].mean(); c=F[F.m=='ctgan'][col].mean()
    ref(ax[k],r,'real',':'); ref(ax[k],c,'CTGAN','--')
    ax[k].set_xscale('log',base=2); ax[k].set_xticks(eps); ax[k].set_xticklabels(['0.5','1','2','4','8']); ax[k].set_xlabel('ε'); ax[k].set_title(t,fontsize=9)
ax[2].set_ylim(.9,1.005)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,-.04))
fig.tight_layout(rect=(0,.08,1,1)); fig.savefig('analysis/figures/fig2_utility.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 3 benign fidelity
fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for k,(col,t) in enumerate([('b_w1','Mean W1 (benign)'),('b_corr','Correlation difference'),('b_tvd_proto','Protocol TVD')]):
    for m in ['hybrid_tree','dpctgan_record','hybrid_public']: band(ax[k],m,col)
    ref(ax[k],F[F.m=='ref_real_benign'][col].mean(),'real',':'); ref(ax[k],F[F.m=='ctgan'][col].mean(),'CTGAN','--')
    ax[k].set_xscale('log',base=2); ax[k].set_xticks(eps); ax[k].set_xticklabels(['0.5','1','2','4','8']); ax[k].set_xlabel('ε'); ax[k].set_title(t+' ↓',fontsize=9)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,-.04))
fig.tight_layout(rect=(0,.08,1,1)); fig.savefig('analysis/figures/fig3_fidelity.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig 4 canary audit paired by seed
cols=[('ctgan',np.inf,'CTGAN\n(no DP)'),('dpctgan_record',8.0,'Record DP\nε=8'),('dpctgan_record',1.0,'Record DP\nε=1'),('hybrid_tree',8.0,'HostDP-Tree\nε=8'),('hybrid_tree',1.0,'HostDP-Tree\nε=1')]
fig,ax=plt.subplots(figsize=(5.2,2.8))
M=np.array([[A[(A.m==m)&(A.eps==e)&(A.seed==s)].canary.values[0] for (m,e,_) in cols] for s in range(5)])
for s in range(5): ax.plot(range(5),M[s],color='#9dc3e6',lw=.9,marker='o',ms=3)
ax.plot(range(5),M.mean(0),color='#1f4e79',lw=2,marker='o',ms=5,label='mean of 5 seeds')
ax.axhline(.5,color='k',ls=':',lw=.8); ax.text(4.25,.5,'chance',va='bottom',fontsize=7)
ax.set_xticks(range(5)); ax.set_xticklabels([c[2] for c in cols],fontsize=8); ax.set_ylabel('Canary-host AUC'); ax.legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig('analysis/figures/fig4_canary.png',dpi=300,bbox_inches='tight'); plt.close()
# Fig. 1 (pipeline schematic) is a static drawing: analysis/figures/fig1_pipeline.png
print('ok')
