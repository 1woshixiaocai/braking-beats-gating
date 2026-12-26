"""Exploratory burden standardization. No simulator, no optimization on outcomes."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib
root=Path(__file__).resolve().parent
cols=['brake_steps','steps','crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step','distance_m']
metrics=['B_pp','brake_steps','steps','V_pp','U_pp','O_pp','A_pp','T_pp','distance_m']
planners={'idm':['front55','front80','now40','now45'],'bc':['front60','front100','now40','now95'],'ppo':['front54','front100','now30','now70']}
more={'idm':('front65',None),'bc':('front65','now50'),'ppo':('front65','now65')}
held=pd.read_csv(root/'held.csv')
new=pd.read_csv(root/'new.csv')
assert len(held)==3240 and len(new)==1350
all_data=pd.concat([held,new])
assert all_data[cols].notna().all().all()
assert all_data.steps.gt(0).all() and all_data.brake_steps.between(0,all_data.steps).all()
assert all_data.crash_or_oor.eq(all_data.crash|all_data.out_of_road).all()
K=['seed','map','density']
assert not all_data.duplicated(['planner','rule']+K).any()
idx=pd.MultiIndex.from_product([range(510,540),sorted(all_data['map'].unique()),[.1,.3,.5]],names=K)
assert len(idx)==270
def get(planner,rule):
 a=all_data[(all_data.planner==planner)&(all_data.rule==rule)].set_index(K).sort_index()
 assert a.index.equals(idx), (planner,rule)
 return a[cols].to_numpy().reshape(30,9,-1).mean(1)
def burden(x):
 return 100*x[...,0]/x[...,1]
def describe(x):
 return np.concatenate([burden(x)[...,None],x[...,0:2],100*x[...,2:7],x[...,7:]],axis=-1)
def blend(low,high,b):
 # (Lbrake + p*(Hbrake-Lbrake))/(Lsteps + p*(Hsteps-Lsteps)) = b / 100
 den=100*(high[...,0]-low[...,0])-b*(high[...,1]-low[...,1])
 with np.errstate(divide='ignore',invalid='ignore'):
  p=(b*low[...,1]-100*low[...,0])/den
 return p
def mixture(a,p):
 # a is (n,4,8) in Front low, Front high, Now low, Now high order
 return (1-p[...,None])*a[:,::2]+p[...,None]*a[:,1::2]
def fit(a,fraction):
 rates=burden(a)
 lower=rates[:,::2].max(1);upper=rates[:,1::2].min(1)
 ok=(lower<upper)
 b=lower+fraction*(upper-lower)
 p=blend(a[:,::2],a[:,1::2],b[:,None])
 assert np.all((p[ok]>=-1e-8)&(p[ok]<=1+1e-8))
 assert np.allclose(burden(mixture(a[ok],p[ok])),b[ok,None])
 return ok,lower,upper,b,p
def means(x,n):
 # one seed draw shared by both rules and all outcomes
 rand=np.random.default_rng(2027)
 z=rand.integers(0,n,(20000,n))
 w=np.array([np.bincount(row,minlength=n) for row in z])/n
 return np.vstack([x.mean(0,keepdims=True),(w@x.reshape(n,-1)).reshape(len(w),*x.shape[1:])])
calib=pd.read_csv(root/'calibration.csv')
assert len(calib)==1080 and set(calib.seed)==set(range(360,370))
ci_idx=pd.MultiIndex.from_product([range(360,370),sorted(all_data['map'].unique()),[.1,.3,.5]],names=K)
def train_record(planner,rule):
 data=calib[(calib.planner==planner)&(calib.rule==rule)].set_index(K).sort_index()
 assert data.index.equals(ci_idx)
 return data[['brake_steps','steps']].to_numpy().reshape(10,9,2).mean(1)
records=[];params=[];sensitivity=[]
for planner,rules in planners.items():
 a=np.stack([get(planner,r) for r in rules],1)
 ca=np.stack([train_record(planner,r) for r in rules],1)
 for design,train,ev,fs in [('calibrated',ca,a,[.5]),('split',a[:15],a[15:],[.5]),('standardized',a,a,[0,.25,.5,.75,1])]:
  samples=means(ev,len(ev))
  train_samples=samples if design=='standardized' else train.mean(0,keepdims=True)
  for f in fs:
   ok,L,H,b,p=fit(train_samples,f)
   assert ok[0], planner
   if design!='standardized':ok=np.ones(len(samples),bool)
   stats=describe(mixture(samples[ok],p if design!='standardized' else p[ok]))
   delta=stats[:,1]-stats[:,0]
   ci=np.percentile(delta[1:],[2.5,97.5],axis=0)
   margin=b[0]*.1
   passed=bool(ci[0,0]>-margin and ci[1,0]<margin) if design!='standardized' else None
   params.append([planner,design,f,L[0],H[0],b[0],*p[0],ok[1:].sum(),margin,passed])
   records.extend([[planner,design,f,k,*stats[0,:,j],delta[0,j],*ci[:,j]] for j,k in enumerate(metrics)])
   # Alternate: bracket the budget by adjacent observed B values after adding 6.5 m grid choices.
   # Compute only as descriptive sensitivity, never use outcomes to rank.
   if design=='standardized':
    alt=[]
    for side in [0,1]:
     data=[(rules[k],a[:,k].mean(0)) for k in [2*side,2*side+1]]
     rule=more[planner][side]
     if rule is not None:data.append((rule,get(planner,rule).mean(0)))
     data.sort(key=lambda z:burden(z[1]))
     for (rl,l),(rh,h) in zip(data,data[1:]):
      if burden(l)-1e-8<=b[0]<=burden(h)+1e-8:
       w=blend(l,h,b[0])
       alt.append(describe((1-w)*l+w*h))
       break
    assert np.allclose(np.array(alt)[:,0],b[0])
    sensitivity.append([planner,f,b[0],*(alt[1]-alt[0])])
pd.DataFrame(records,columns=['planner','design','fraction','metric','Front','Now','delta','lo','hi']).to_csv(root/'estimates.csv',index=False)
pd.DataFrame(params,columns=['planner','design','fraction','overlap_lo','overlap_hi','target','prob_high_F','prob_high_N','feasible_resamples','ten_pct','exploratory_equivalence']).to_csv(root/'parameters.csv',index=False)
pd.DataFrame(sensitivity,columns=['planner','fraction','target',*metrics]).to_csv(root/'adjacent.csv',index=False)

# Second burden definition: command counts per drive; no travel-length denominator.
by_count=[]
for planner,rules in planners.items():
 a=np.stack([get(planner,r) for r in rules],1)
 z=means(a,len(a))
 lower=z[:,::2,0].max(axis=1)
 upper=z[:,1::2,0].min(axis=1)
 valid=lower<upper
 assert valid[0]
 target=(lower[valid]+upper[valid])/2
 z=z[valid]
 p=(target[:,None]-z[:,::2,0])/(z[:,1::2,0]-z[:,::2,0])
 assert np.all((p>=0)&(p<=1))
 stats=describe(mixture(z,p))
 assert np.allclose(stats[:,:,1],target[:,None])
 delta=stats[:,1]-stats[:,0]
 ci=np.percentile(delta[1:],[2.5,97.5],axis=0)
 by_count.extend([[planner,target[0],valid[1:].sum(),k,*stats[0,:,j],delta[0,j],*ci[:,j]] for j,k in enumerate(metrics)])
pd.DataFrame(by_count,columns=['planner','target_brakes','feasible_resamples','metric','Front','Now','delta','lo','hi']).to_csv(root/'counts.csv',index=False)
