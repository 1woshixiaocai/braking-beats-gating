"""Independent check of the paired 6.5 m vs 10 m grid experiment."""
from pathlib import Path
import json,sys
import pandas as pd,numpy as np
base=Path(sys.argv[1]);r=base/'paired_run'
h=pd.read_csv(base/'held.csv');f=pd.read_csv(r/'new.csv')
assert len(f)==1350 and len(h)==3240
assert set(zip(f.planner,f.rule))=={('idm','front65'),('bc','front65'),('bc','now50'),('ppo','front65'),('ppo','now65')}
t=pd.concat([h,f],ignore_index=True)
keys=['seed','map','density']
assert not t.duplicated(['planner','rule',*keys]).any()
assert set(t.seed)==set(range(510,540)) and set(t['map'])=={'SSS','X','C'} and set(t.density)=={.1,.3,.5}
assert (t.groupby(['planner','rule']).size()==270).all()
assert (t.crash_or_oor==np.maximum(t.crash,t.out_of_road)).all() and (t.crash_vehicle<=t.crash).all()
assert t.steps.between(1,600).all() and (t.brake_steps<=t.steps).all()
S=pd.read_csv(r/'summary.csv').set_index(['planner','outcome'])
W=np.random.default_rng(20270517).multinomial(30,[1/30]*30,20000)
def exact(d):
 def sums(z):
  a=np.array([0])
  for e in z:a=np.r_[a-e,a+e]
  return np.sort(a)
 a,b=sums(d[:15]),sums(d[15:])
 k=abs(d.sum())
 if k==0:return 1.
 return (np.searchsorted(b,-k-a,'right')+len(b)-np.searchsorted(b,k-a,'left')).sum()/2**30
pv=[];hv=[]
for m,rules in [('idm',['front65','now45','front80','now45']),('bc',['front65','now50','front100','now95']),('ppo',['front65','now65','front100','now70'])]:
 arms=[t[(t.planner==m)&(t.rule==a)].set_index(keys).sort_index() for a in rules]
 assert all(a.index.equals(arms[0].index) for a in arms)
 for k in ['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','brake_share']:
  y=S.loc[m,k]
  def totals(a,x):return a[x].groupby(level=0).sum().values
  if k=='brake_share':
   z=np.array([100*a.brake_steps.sum()/a.steps.sum() for a in arms])
   draws=[100*W.dot(totals(a,'brake_steps'))/W.dot(totals(a,'steps')) for a in arms]
  else:
   z=np.array([100*a[k].mean() for a in arms])
   d=totals(arms[3],k)-totals(arms[2],k)-totals(arms[1],k)+totals(arms[0],k)
   if k=='crash_vehicle':
    pv.append(exact(d));hv.append(y.holm3)
    assert np.isclose(y.p,pv[-1])
    print(m,'V counts',np.rint(z*2.7).astype(int), 'paired change',round(y.change_pp,4),'CI',y.lo,y.hi,'pH',y.holm3)
  boot=(draws[3]-draws[2])-(draws[1]-draws[0]) if k=='brake_share' else W.dot(d)*100/270
  assert np.allclose(y[['F65','N65','F100','N100']],z)
  assert np.allclose(y[['lo','hi']],np.percentile(boot,[2.5,97.5]),atol=1e-8)
  assert np.isclose(y.change_pp,z[3]-z[2]-z[1]+z[0])
assert np.allclose(np.minimum(1,np.maximum.accumulate(np.sort(pv)*[3,2,1])),np.array(hv)[np.argsort(pv)])
print('Independent check passed: 1350 new, 1620 reused, 15 contrasts.')
