"""Run next to fair.py and data files after extracting fair_results.zip."""
from pathlib import Path
import json,sys,hashlib,itertools,math
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'server'))
import fair
import study
sys.path.insert(0,str(P.parent/'analysis'))
from check import exact,ci,check_events
f=json.loads((P/'protocol.json').read_text())
assert fair.sha(P/'fair.py')==f['code'] and study.digest()==f['parent']
arms=fair.arms
M=fair.models
S=json.loads((P/'selected.json').read_text())
K=['planner','map','density','seed','rule']
def load(name,seeds,arms_):
    t=pd.read_csv(P/(name+'.csv'))
    expect={(m,g,d,s,k) for m in M for g,d in (fair.cells if name!='pilot' else [('X',.3)]) for s in seeds for k in arms_[m]}
    assert len(t)==len(expect) and set(t.set_index(K).index)==expect
    check_events(t)
    assert (t.block_ids=='I'+t['map']).all() and (t.steps.between(1,600)).all()
    assert (t.crash==t[['crash_vehicle','crash_object','crash_sidewalk','crash_building','crash_human']].max(axis=1)).all()
    assert (t.crash_or_oor==t[['crash','out_of_road']].max(axis=1)).all()
    assert (t.brake_steps<=t.trigger_steps).all() and (t.added_brake_steps<=t.brake_steps).all()
    assert (t[t.rule=='base'].brake_steps==0).all()
    assert (t[t.rule.str.startswith(('all','mpc'))].brake_steps==t[t.rule.str.startswith(('all','mpc'))].trigger_steps).all()
    print(name,len(t),int(t.steps.sum()))
    return t
fixed=['base']+[a+'35' for a in arms]
pilot=load('pilot',[901],{m:fixed for m in M})
t=load('tune',range(360,370),{m:[a+str(d) for a in arms for d in fair.grid] for m in M})
assert fair.choose(t.to_dict('records'))[0]==S
v=load('test',range(400,430),{m:set(fixed+[r for z in S[m].values() for r in z.values()]) for m in M})
def stats(t):
    r=t.groupby(['planner','rule'])[['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step','brake_steps','steps','brake_onsets','distance_m']].sum()
    r.columns=['V','U','O','A','T','brakes','steps','onsets','metres']
    r['B']=100*r.brakes/r.steps
    r['starts_km']=1000*r.onsets/r.metres
    return r
q=stats(t);h=stats(v)
q.to_csv(P/'calibration.csv');h.to_csv(P/'evaluation.csv')
for m in M:
 for a in arms:
    x=q.loc[m];x=x[x.index.str.startswith(a)].copy()
    x['excess']=(x.B-1).clip(lower=0)
    for mode,sort in [('budget',['excess']),('best',[])]:
        r=x.sort_index().sort_values(sort+['V','U','A','B'],ascending=[True]*len(sort)+[True,True,False,True],kind='stable').index[0]
        assert r==S[m][a][mode]
def pick(m,a,mode):
    if a=='base':return a
    return a+'35' if mode=='fixed' else S[m][a][mode]
def sel(m,k):
    return v[(v.planner==m)&(v.rule==k)].set_index(['seed','map','density']).sort_index()
summary=[];rows=[]
for mode in ['best','budget','fixed']:
 for m in M:
    for a in arms+['base']:
        k=pick(m,a,mode)
        summary.append([mode,m,a,k,q.loc[(m,k),'B'] if a!='base' else 0,*h.loc[(m,k),['V','U','O','A','T','B','starts_km']]])
    for a,b in itertools.combinations(['now','front','all','mpc','base'],2):
        l,r=[sel(m,pick(m,k,mode)) for k in (a,b)]
        for y in ['crash_vehicle','crash_or_oor','arrive_dest','out_of_road','max_step']:
            d=l[y]-r[y];x=d.groupby('seed').sum().to_numpy()
            assert len(x)==30 and len(d)==270
            rows.append([mode,m,a,b,y,int((d<0).sum()),int((d>0).sum()),*ci(x*100/9),exact(x)])
z=pd.DataFrame(rows,columns=['mode','model','a','b','metric','B_only','A_only','diff','lo','hi','p'])
ix=z.query("mode=='best' and a=='now' and b=='front' and metric=='crash_vehicle'").sort_values('p')
z.loc[ix.index,'holm']=np.minimum(1,np.maximum.accumulate(ix.p.to_numpy()*[3,2,1]))
z.to_csv(P/'contrasts.csv',index=False)
s=pd.DataFrame(summary,columns=['mode','model','family','rule','trainB','V','U','O','A','T','B','per_km'])
s.to_csv(P/'results.csv',index=False)
print(s.query("mode=='best'").round(3).to_string(index=False))
print(z.loc[ix.index].to_string(index=False))
matches=[]
for m in M:
    a=sel(m,'front35')
    for k in fixed:
        b=sel(m,k)
        matches.append([m,k,*[np.isclose(a[y],b[y],equal_nan=True).sum() for y in ['first_trigger_s','first_trigger_beta','first_trigger_tau']]])
pd.DataFrame(matches,columns=['model','rule','same_time','same_predicted_angle','same_throttle']).to_csv(P/'agreement.csv',index=False)

