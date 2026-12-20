"""Generate the manuscript figures, using the two bearing measurements
of a single target within each Front first alert. No cross-policy filtering.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Rectangle
P=Path(__file__).resolve().parent
O=P/'results'
OUT=P.parent/'paper'
OUT.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,
        'xtick.major.width':.55,'ytick.major.width':.55,'xtick.major.size':2.4,
        'ytick.major.size':2.4,'xtick.major.pad':2.3,'ytick.major.pad':2.3,
        'axes.labelpad':2.4,'axes.titlepad':4,'axes.titleweight':'bold'})
navy='#154971';red='#B64513';gray='#586875';teal='#00665D'
def save(fig,n):
    fig.savefig(OUT/(n+'.pdf'),bbox_inches='tight',pad_inches=.02,metadata={'CreationDate':None})
    plt.close(fig)
def geometry():
    f,ax=plt.subplots(figsize=(3.43,1.16))
    ax.set_aspect('equal')
    ax.set_xlim(-.3,7.85);ax.set_ylim(-.65,1.75)
    ax.axis('off')
    ax.plot([0,6],[0,1],color=navy,lw=1.2)
    ax.plot([6,6],[0,1],color=red,lw=1.4)
    ax.add_patch(Rectangle((6,0),.21,.21,fill=False,ec=red,lw=.7))
    ax.add_patch(Arc((0,0),3.9,3.9,theta1=0,theta2=np.degrees(np.arctan(1/6)),color=navy,lw=1))
    ax.annotate('',xy=(7.77,0),xytext=(0,0),arrowprops=dict(arrowstyle='->',lw=.8,color=gray))
    ax.scatter(np.arange(1,6),np.zeros(5),s=8,c='#83919D',zorder=5)
    ax.scatter([0,6],[0,0],s=23,c=[navy,red],zorder=6)
    ax.scatter(6,1,s=24,c='#111D23',marker='s',zorder=6)
    ax.text(.02,-.46,'Ego now',c=navy,weight='bold')
    ax.text(6,-.46,'Ego at 0.6 s',c=red,weight='bold',ha='center')
    ax.text(6,1.29,'Stationary target',ha='center')
    ax.text(2.1,.68,'9.5°',color=navy,ha='center',weight='bold')
    ax.text(6.35,.33,'90°',color=red,weight='bold')
    save(f,'geometry')
def labels():
    t=pd.read_csv(O/'first_alerts.csv')
    f,axes=plt.subplots(1,2,sharey=True,figsize=(3.47,1.72))
    f.subplots_adjust(wspace=.18,left=.14,right=.97,bottom=.21,top=.87)
    for ax,(m,title) in zip(axes,[('idm','IDM'),('bc','BC-200')]):
        z=t[t.planner==m]
        ax.set_title(title+'  (n = %d)'%len(z),fontsize=8)
        ax.fill_between([0,45],45,135,color='#FBE6D7')
        for k in [45,135]:
            ax.axhline(k,c=gray,ls='--' if k==45 else ':',lw=.6)
        ax.axvline(45,c=gray,ls='--',lw=.6)
        k=(z.now_class=='F')&(z.late_class=='L')
        for b,c,shape in [(~k,navy,'o'),(k,red,'^')]:
            ax.scatter(abs(z.now[b]),abs(z.late[b]),c=c,marker=shape,s=8,alpha=.8,lw=0,clip_on=False)
        ax.set(xlim=(0,180),ylim=(0,180),xticks=[0,45,90,135,180],yticks=[0,45,90,135,180])
        ax.tick_params(labelsize=6.6)
    axes[0].set_ylabel('At minimum (deg)')
    f.text(.55,-.04,'Current absolute bearing (deg)',ha='center')
    save(f,'angles')
def sweep():
    t=pd.read_csv(O/'burden_results.csv')
    u=pd.read_csv(O/'bearing_results.csv')
    f,axes=plt.subplots(1,2,sharey=True,figsize=(3.52,1.86))
    f.subplots_adjust(wspace=.15,left=.14,right=.99,bottom=.24,top=.85)
    for ax,(m,title) in zip(axes,[('idm','IDM'),('bc','BC-200')]):
        ax.set_title(title,fontsize=8)
        ax.grid(axis='y',c='#DFE5EB',lw=.5)
        ax.set_axisbelow(True)
        for r,c,marker,ls in [('all',navy,'o','-'),('front',red,'s','--')]:
            z=t[(t.planner==m)&t.rule.str.startswith(r)].sort_values('margin')
            assert list(z.margin)==list(np.arange(2,5.1,.5))
            y=z.crash_vehicle*100/z.n
            ax.plot(z.brake_pct,y,ls,c=c,lw=.9,marker=marker,ms=3.6,mfc='white',mew=.8)
            h=z.margin==3.5
            ax.plot(z.brake_pct[h],y[h],marker=marker,ms=4.6,c=c)
        z=u[(u.planner==m)&(u.rule=='now05')]
        ax.scatter(z.brake_pct,z.crash_vehicle*100/z.n,marker='D',s=16,c=teal,zorder=7,edgecolor='white',lw=.4)
        ax.tick_params(labelsize=7)
        ax.set_xlim(left=-.22)
    axes[0].set_ylabel('Vehicle collision (%)')
    f.text(.55,.04,'Full-brake commands (% of steps)',ha='center')
    f.legend(handles=[Line2D([0],[0],lw=1,marker=k,c=c,ls=s,ms=4,label=l) for k,c,s,l in [('o',navy,'-','All'),('s',red,'--','Front'),('D',teal,'','Now')]],loc='upper center',bbox_to_anchor=(.55,.024),frameon=False,ncol=3,borderaxespad=0,columnspacing=1.1,handlelength=1.5)
    save(f,'sweep')
if __name__=='__main__':
    geometry()
    labels()
    if (O/'burden_results.csv').exists():sweep()

