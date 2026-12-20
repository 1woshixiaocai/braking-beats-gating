from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
P=Path(__file__).resolve().parent
O=P.parent/'paper'
O.mkdir(exist_ok=True)
z=pd.read_csv(P/'results.csv')
m=['idm','bc','ppo']
names=['IDM','BC-200','PPO']
arms=['front','now','all','mpc']
labels=['Front','Now','All','Search']
t=pd.read_csv(P/'calibration.csv')
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.6,'xtick.major.size':2,'ytick.major.size':2})
fig,axs=plt.subplots(1,3,figsize=(7.02,1.66),sharey=True)
fig.subplots_adjust(left=.08,right=.99,bottom=.24,top=.84,wspace=.12)
for ax,k,n in zip(axs,m,names):
    for a,l,c,mark,ls in zip(arms,labels,['#A94313','#007560','#174669','#7155A1'],['s','D','o','^'],['--','-','-.',':']):
        x=t[(t.planner==k)&t.rule.str.startswith(a)].sort_values('rule')
        assert len(x)==7
        ax.plot(np.arange(2,5.5,.5),100*x.V/90,ls,color=c,label=l,marker=mark,ms=3,mfc='white',lw=1)
    ax.set_xticks([2,3,4,5])
    ax.grid(axis='y',alpha=.25)
    ax.set_title(n,fontweight='bold',fontsize=8)
axs[0].set_ylabel('Vehicle collision (%)')
fig.text(.53,.009,'Distance threshold (m)',ha='center')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,bbox_to_anchor=(.53,.003),frameon=False)
fig.savefig(O/'calibration.pdf',bbox_inches='tight',pad_inches=.02,metadata={'CreationDate':None})
def write(name,lines):
    (O/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
rows=[]
for i,(k,n) in enumerate(zip(m,names)):
    if i:rows.append(r'\midrule')
    for a,l in zip(['base']+arms,['Base']+labels):
        x=z[(z.model==k)&(z.family==a)].set_index('mode')
        fmt=lambda r:'--' if r=='base' else '%.1f'%(int(r[-2:])/10)
        u=x.loc['best'];v=x.loc['budget']
        vals=[n if a=='base' else '',l,fmt(u.rule),int(u.V),int(u.U),int(u.A),f'{u.B:.2f}',fmt(v.rule),int(v.V),f'{v.B:.2f}']
        rows.append('&'.join(map(str,vals))+r'\\')
write('tuned.tex',rows)
t=pd.read_csv(P/'contrasts.csv')
lines=[]
for k,n in zip(m,names):
    r=t[(t.model==k)&t.holm.notna()].iloc[0]
    p=f'{r.holm:.4f}' if r.holm>=.0001 else '$<0.0001$'
    lines.append(n+'&0.5&$%.2f$&$[%.2f,%.2f]$&'%(r['diff'],r.lo,r.hi)+p+r'\\')
write('effects.tex',lines)

