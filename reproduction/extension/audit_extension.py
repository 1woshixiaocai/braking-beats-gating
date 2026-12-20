"""Run from the extracted archive after fair/audit.py. No simulator required."""
import sys,hashlib,json,itertools
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
A=P.parent/'fair'
sys.path.insert(0,str(P.parent/'analysis'))
from check import check_events,ci,exact
arms=['front','now','all','mpc']
models=['idm','bc','ppo']
key=['planner','map','density','seed','rule']
def read(f):return pd.read_csv(f)
def verify(t,config,seeds,smoke=False):
    expected={(m,g,d,s,r) for m in models for g,d in ([('X',.3)] if smoke else itertools.product(['SSS','X','C'],[.1,.3,.5])) for s in seeds for r in config[m]}
    assert len(t)==len(expected) and set(t.set_index(key).index)==expected
    check_events(t)
    assert (t.block_ids=='I'+t['map']).all() and t.steps.between(1,600).all()
    assert np.allclose(t.rule.str[-2:].astype(int)*.1,t.threshold)
    assert (t.crash==t[['crash_vehicle','crash_object','crash_sidewalk','crash_building','crash_human']].max(axis=1)).all()
    assert (t.crash_or_oor==t[['crash','out_of_road']].max(axis=1)).all()
    assert (t.brake_steps<=t.trigger_steps).all() and (t.added_brake_steps<=t.brake_steps).all()
    z=t[t.rule.str.contains('all|mpc')]
    assert (z.trigger_steps==z.brake_steps).all()
    print('verified',len(t),'episodes',int(t.steps.sum()),'steps')
def rules(grid):return {m:[a+str(d) for a in arms for d in grid] for m in models}
old=json.loads((A/'selected.json').read_text())
train=read(A/'tune.csv')
verify(train,rules(range(20,51,5)),range(360,370))
B=np.random.default_rng(42).integers(0,10,(10000,10))
stability=[]
def stability_analysis(z,sel,n):
    for m in models:
        for a in arms:
            grouped=z[(z.planner==m)&z.rule.str.startswith(a)].groupby(['seed','rule'])[['crash_vehicle','crash_or_oor','arrive_dest','brake_steps','steps']].sum().values.reshape(10,n,5)
            draws=np.concatenate([grouped.sum(0)[None],grouped[B].sum(axis=1)])
            v,u,r,b,s=draws.transpose(2,0,1)
            order=np.lexsort((np.broadcast_to(np.arange(n),v.shape),b/s,-r,u,v),axis=1)[:,0]
            d=20+int(order[0])*5
            assert sel[m][a]['best']==a+str(d)
            ids=np.bincount(order[1:],minlength=n)/100.
            stability.append([n,m,a,d/10,ids[order[0]],*ids])
    pd.DataFrame(stability,columns=['grid','model','rule','chosen','retained_pct']+['freq_'+str(i) for i in range(20,20+5*n,5)]).to_csv(P/'stability.csv',index=False)
stability_analysis(train,old,7)
prior=read(A/'contrasts.csv')
print(prior.query("mode=='budget' and a=='now' and b=='front' and metric=='crash_vehicle'").round(5).to_string(index=False))
if not (P/'expanded.json').exists():sys.exit()
lock=json.loads((P/'lock.json').read_text())
for file,k in [(P/'extension.py','code'),(A/'fair.py','fair'),(A/'tune.csv','original')]:assert hashlib.sha256(file.read_bytes()).hexdigest()==lock[k]
assert lock['study']==json.loads((A/'protocol.json').read_text())['parent']
verify(read(P/'smoke.csv'),{m:['lag'+a+'55' for a in arms] for m in models},[902],True)
extra=read(P/'extra.csv');verify(extra,rules([55,60,65]),range(360,370))
sel=json.loads((P/'expanded.json').read_text())
train=pd.concat([train,extra],ignore_index=True)
stability_analysis(train,sel,10)
test=read(P/'held.csv')
def get(m,a,mode):
    return ('lag' if mode=='lag' else '')+(old if mode=='old' else sel)[m][a]['best']
modes=['old','wide','lag']
verify(test,{m:set(get(m,a,k) for a in arms for k in modes) for m in models},range(450,480))
def pick(m,a,k):
    return test[(test.planner==m)&(test.rule==get(m,a,k))].set_index(['seed','map','density']).sort_index()
totals=[];pairs=[]
for m in models:
    for a in arms:
        for k in modes:
            w=pick(m,a,k)
            totals.append([m,a,k,get(m,a,k),*w[['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step']].sum(),100*w.brake_steps.sum()/w.steps.sum()])
    def compare(label,left,right):
        for metric in ['crash_vehicle','crash_or_oor','arrive_dest','out_of_road','max_step']:
            d=left[metric]-right[metric]
            z=d.groupby('seed').sum().to_numpy()
            assert len(d)==270 and len(z)==30
            pairs.append([m,label,metric,(d<0).sum(),(d>0).sum(),*ci(z*100/9),exact(z)])
    for k in modes:
        compare(k,pick(m,'now',k),pick(m,'front',k))
    for a in arms:
        compare('expand_'+a,pick(m,a,'wide'),pick(m,a,'old'))
        compare('delay_'+a,pick(m,a,'lag'),pick(m,a,'wide'))
    for k in ['old','wide']:
        gap=pick(m,'now',k).select_dtypes('number')-pick(m,'front',k).select_dtypes('number')
        if k=='old':prev=gap
        else:compare('change_in_contrast',gap,prev)
out=pd.DataFrame(totals,columns=['planner','arm','mode','rule','V','U','O','A','T','B'])
out.to_csv(P/'outcomes.csv',index=False)
df=pd.DataFrame(pairs,columns=['planner','contrast','metric','less','more','delta','lo','hi','p'])
family=df.query("contrast=='wide' and metric=='crash_vehicle'").sort_values('p')
df.loc[family.index,'holm']=np.minimum(1,np.maximum.accumulate(family.p.to_numpy()*[3,2,1]))
df.to_csv(P/'paired.csv',index=False)
print(df.query("metric=='crash_vehicle' and contrast in ['old','wide','lag']").round(5).to_string(index=False))
print(out.pivot(index=['planner','arm'],columns='mode',values='V'))
rows=[]
for m,nm in zip(models,['IDM','BC-200','PPO']):
    if rows:rows.append(r'\midrule')
    for a,l in zip(arms,['Front','Now','All','Search']):
        z=out[(out.planner==m)&(out.arm==a)].set_index('mode')
        v=z.loc['wide'];h=z.loc['lag']
        stable=next(s[4] for s in stability if s[:3]==[10,m,a])
        row=[nm if a=='front' else '',l,int(v.rule[-2:])/10,f'{stable:.0f}',z.loc['old','V'],v.V,h.V,v.U,h.U]
        rows.append('&'.join(map(str,row))+r'\\')
(P.parent/'paper'/'extension.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')

