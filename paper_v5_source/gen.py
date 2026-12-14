import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
from scipy.optimize import brentq
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300})
names=['Rate','urg\\_count','flow\\_duration','rst\\_count','IAT','Header\\_Length','Duration','Tot size','syn\\_count','Protocol Type','Min','Tot sum','Variance','Max']
pn=[n.replace('\\_','_') for n in names]
dirs=['Cost','Benefit','Benefit','Benefit','Benefit','Benefit','Benefit','Benefit','Benefit','Cost','Benefit','Benefit','Benefit','Benefit']
E=np.array([6.984866203886192e-06,0.1813343494413578,0.1245142320958283,0.1660090995422987,0.0014218464801614,0.1340307309610561,0.0005274564936412,0.0723453746481205,0.0630351644877378,0.0015247932476066,0.0637915009796158,0.0376633181185405,0.0701348011946381,0.083660347443193])
C=np.array([0.0219854898340216,0.0318624709491013,0.0002483286461759,0.0384952858543629,0.1384807519600658,0.0456869574489042,0.054444706408131,0.0282555448475448,0.1049397203466899,0.2450560855515752,0.0320798217657469,0.0251389927094015,0.2180395385431711,0.0152863051351071])
Q=np.full(14,1/14)
col={'Entropy':'#0072B2','CRITIC':'#D55E00','Equal':'#009E73'}; hat={'Entropy':'//','CRITIC':'\\\\','Equal':'..'}; mk={'Entropy':'o','CRITIC':'s','Equal':'^'}
W={'Entropy':E,'CRITIC':C,'Equal':Q}
# ---- tables
def fmt(v):
    return '$7.0{\\times}10^{-6}$' if v<1e-4 else f'{v:.4f}'
with open('tab_weights.tex','w') as f:
    for n,d,e,c,q in zip(names,dirs,E,C,Q):
        f.write(f'{n} & {d} & {fmt(e)} & {fmt(c)} & {q:.4f} \\\\\n')
def gini(w):
    w=np.sort(w);n=len(w);return (2*np.sum(np.arange(1,n+1)*w)/(n*w.sum()))-(n+1)/n
with open('tab_diag.tex','w') as f:
    for k,w in W.items():
        top3=np.sort(w)[::-1][:3].sum()
        mn=w.min(); mnf='$7.0{\\times}10^{-6}$' if mn<1e-4 else ('$2.5{\\times}10^{-4}$' if mn<1e-3 else f'{mn:.4f}')
        f.write(f'{k} & {1/np.sum(w**2):.2f} & {gini(w):.3f} & {w.max():.3f} & {mnf} & {(w<0.01).sum()} & {top3*100:.1f} \\\\\n')
sp=spearmanr(E,C)[0]; kt=kendalltau(E,C)[0]
print('spearman',sp,'kendall',kt,'L1',np.abs(E-C).sum(),np.abs(E-Q).sum(),np.abs(C-Q).sum())
# ---- demotion boundary
rho,alpha=0.5,1.0; tb,tm,kap,mu,dl=0.35,0.65,10.0,0.5,0.08
sig=lambda z:1/(1+np.exp(-z)); tau=lambda T: tb+(tm-tb)*sig(kap*(T-mu))
Tc=brentq(lambda T:T-(tau(T)-dl),0,1); print('Tc',Tc,'q0',1-2*Tc)
def kmin(w,q):
    need=2*Tc-(1-q); need=1-need  # sum of anomalous weights must exceed this
    cs=np.cumsum(np.sort(w)[::-1]); 
    if need>=1: return np.nan
    return int(np.searchsorted(cs,need,side='right')+1)
qs=[0.5,0.7,0.89]
with open('tab_kmin.tex','w') as f:
    for q in qs:
        f.write(f'{q:.2f} & {1.0-(2*Tc-(1-q)):.3f} & {kmin(E,q)} & {kmin(C,q)} & {kmin(Q,q)} \\\\\n')
        print(q,kmin(E,q),kmin(C,q),kmin(Q,q))
# ---- Fig 1
fig,ax=plt.subplots(figsize=(7.16,2.7))
x=np.arange(14); bw=0.27
for i,(k,w) in enumerate(W.items()):
    ax.bar(x+(i-1)*bw,np.maximum(w,1e-6),bw,bottom=0,color=col[k],hatch=hat[k],edgecolor='black',linewidth=0.4,label=k)
ax.set_yscale('log'); ax.set_ylim(1e-6,1); ax.axhline(1/14,color='k',ls='--',lw=0.7)
ax.text(13.6,1/14*1.15,'1/14',ha='right',fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(pn,rotation=35,ha='right'); ax.set_ylabel('Weight $w_j$ (log scale)')
ax.legend(ncol=3,loc='upper center',frameon=False,fontsize=7); ax.grid(axis='y',ls=':',lw=0.4)
fig.tight_layout(); fig.savefig('fig1_weights.pdf'); plt.close(fig)
# ---- Fig 2
fig,(a,b)=plt.subplots(1,2,figsize=(7.16,2.5))
for k,w in W.items():
    cs=np.cumsum(np.sort(w)[::-1]); a.plot(np.arange(1,15),cs,marker=mk[k],ms=3.5,lw=1,color=col[k],label=k)
a.set_xlabel('Number of channels (largest weights first)'); a.set_ylabel('Cumulative weight'); a.grid(ls=':',lw=0.4); a.legend(frameon=False,fontsize=7); a.set_title('(a)',fontsize=8)
qg=np.linspace(0.40,0.89,50)
for k,w in W.items():
    b.step(qg,[kmin(w,q) for q in qg],where='post',color=col[k],lw=1.2,label=k)
b.set_xlabel('Layer-1 attack probability $q$'); b.set_ylabel('Min. anomalous channels for demotion'); b.grid(ls=':',lw=0.4); b.set_title('(b)',fontsize=8)
b.set_yticks(range(0,15,2))
fig.tight_layout(); fig.savefig('fig2_analysis.pdf'); plt.close(fig)
# ---- Fig 3 latency
fig,ax=plt.subplots(figsize=(3.5,2.5))
ops=['Scoring\n$\\mathbf{w}^\\top\\mathbf{r}$','Streaming\nupdate','Batch\nrecompute']
lat={'Entropy':[2.061,17.123,174.357],'CRITIC':[2.145,68.791,448.944],'Equal':[2.005,0.881,3.878]}
xx=np.arange(3);bw=0.26
for i,(k,v) in enumerate(lat.items()):
    ax.bar(xx+(i-1)*bw,v,bw,color=col[k],hatch=hat[k],edgecolor='black',linewidth=0.4,label=k)
ax.set_yscale('log'); ax.set_xticks(xx); ax.set_xticklabels(ops); ax.set_ylabel('Mean latency ($\\mu$s)'); ax.legend(frameon=False,fontsize=7,loc='upper left'); ax.grid(axis='y',ls=':',lw=0.4)
fig.tight_layout(); fig.savefig('fig3_latency.pdf'); plt.close(fig)
