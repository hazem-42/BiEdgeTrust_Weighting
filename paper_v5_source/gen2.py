import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':0.6,'pdf.fonttype':42})
C={'Entropy':'#0072B2','CRITIC':'#D55E00','Equal':'#009E73'}
M={'Entropy':'o','CRITIC':'s','Equal':'^'}
S=['Entropy','CRITIC','Equal']
spec=dict(Equal=.9709,Entropy=.8990,CRITIC=.9932); rec=dict(Equal=.9958,Entropy=.9979,CRITIC=.9940)
# ---- Fig 3: operating points
fig,ax=plt.subplots(1,2,figsize=(7.16,2.7))
a=ax[0]
for s in S:
    a.scatter(1-spec[s],rec[s],c=C[s],marker=M[s],s=40,label=s,zorder=3,edgecolor='k',linewidth=.4)
    a.annotate(f'({1-spec[s]:.4f}, {rec[s]:.4f})',(1-spec[s],rec[s]),textcoords='offset points',xytext=(6,-9 if s!='Entropy' else 6),fontsize=6.5)
a.set_xlim(0,0.13); a.set_ylim(0.9930,1.0005)
a.set_xlabel('False-positive rate (1 - specificity)'); a.set_ylabel('True-positive rate (recall)')
a.set_title('(a) Full pipeline, all flows (P2, 25 runs)',fontsize=8); a.grid(alpha=.3,lw=.4); a.legend(loc='lower right',frameon=False)
b=ax[1]
gz=dict(Entropy=(.9291,.9654),CRITIC=(.0131,.0179),Equal=(.2441,.4513))
b.plot([0,1],[0,1],'--',c='gray',lw=.8,label='chance')
for s in S:
    f,t=gz[s]; b.scatter(f,t,c=C[s],marker=M[s],s=40,zorder=3,edgecolor='k',linewidth=.4,label=f'{s}: J = {t-f:.3f}')
b.set_xlim(-.02,1.02); b.set_ylim(-.02,1.02); b.set_aspect('equal')
b.set_xlabel('False-positive rate in band'); b.set_ylabel('True-positive rate in band')
b.set_title('(b) Band $0.35<q<0.65$: 381 benign, 780 attack',fontsize=8); b.grid(alpha=.3,lw=.4); b.legend(loc='lower right',frameon=False)
fig.tight_layout(); fig.savefig('fig3_ops.pdf'); plt.close()
# ---- Fig 4: prevalence
def mcc(t,s,pi):
    tp=pi*t; fn=pi*(1-t); tn=(1-pi)*s; fp=(1-pi)*(1-s)
    return (tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
x=np.linspace(0.02,0.995,400)
rep={'Equal':{.0233:.9047,.90:.8823,.99:.5140},'Entropy':{.0233:.9035,.90:.6930,.99:.2910},'CRITIC':{.0233:.8877,.90:.9644,.99:.7736}}
fig,a=plt.subplots(figsize=(3.5,2.7))
for s in S:
    a.plot(x,mcc(rec[s],spec[s],1-x),c=C[s],lw=1.2)
    xs=sorted(rep[s]); a.scatter(xs,[rep[s][k] for k in xs],c=C[s],marker=M[s],s=26,edgecolor='k',linewidth=.4,zorder=3,label=s)
a.set_xlabel('Benign share of traffic'); a.set_ylabel('MCC'); a.set_ylim(0,1.0); a.grid(alpha=.3,lw=.4); a.legend(loc='lower left',frameon=False)
fig.tight_layout(); fig.savefig('fig4_prev.pdf'); plt.close()
# crossings
for s1,s2 in [('CRITIC','Equal'),('CRITIC','Entropy'),('Equal','Entropy')]:
    d=mcc(rec[s1],spec[s1],1-x)-mcc(rec[s2],spec[s2],1-x); i=np.where(np.sign(d[:-1])!=np.sign(d[1:]))[0]
    print(s1,s2,'cross at benign share',x[i] if len(i) else 'none')
# ---- Fig 5: standalone
auc=dict(Equal=.9758,Entropy=.9843,CRITIC=.9572); tpr=dict(Equal=.8457,Entropy=.9341,CRITIC=.2782)
fig,ax=plt.subplots(1,2,figsize=(3.5,2.5))
for a,d,t,yl in [(ax[0],auc,'ROC-AUC',(0.94,1.0)),(ax[1],tpr,'TPR at 1% FPR',(0,1.0))]:
    for i,s in enumerate(S):
        a.bar(i,d[s],color=C[s],edgecolor='k',linewidth=.4,hatch={'Entropy':'//','CRITIC':'\\\\','Equal':'..'}[s])
        a.text(i,d[s]+(0.002 if t=='ROC-AUC' else 0.015),f'{d[s]:.3f}',ha='center',fontsize=6.5)
    a.set_xticks(range(3)); a.set_xticklabels(['Ent.','CRIT.','Equal'],fontsize=7); a.set_ylim(*yl); a.set_title(t,fontsize=8); a.grid(axis='y',alpha=.3,lw=.4)
ax[0].axhline(.9903,ls='--',c='k',lw=.8); ax[0].text(2.45,.9908,'rst_count alone',ha='right',fontsize=6.2)
fig.tight_layout(); fig.savefig('fig5_standalone.pdf'); plt.close()
