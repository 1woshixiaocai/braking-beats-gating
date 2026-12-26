from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
from collections import Counter
root=Path(sys.argv[1])
r=root/'runs_extra'
res=json.loads((r/'results.json').read_text())
frozen=json.loads((r/'frozen.json').read_text())
held=pd.read_csv(r/'held.csv')
cal=pd.concat([pd.read_csv(p) for p in [root/'tune.csv',root/'extra.csv',r/'wide.csv',r/'fine.csv'] if p.exists()])
cal=cal[cal.rule.str.startswith(('front','now'))]
assert set(held.seed)==set(range(510,540)) and set(cal.seed)==set(range(360,370))
keys=['seed','map','density']
for df,n in [(held,270),(cal,90)]:
 assert not df.duplicated(['planner','rule']+keys).any()
 assert (df.groupby(['planner','rule']).size()==n).all()
 assert df.block_ids.str[1:].eq(df['map']).all() or all(b.endswith(m) for b,m in zip(df.block_ids,df['map']))
 assert (df.crash_vehicle<=df.crash).all() and (df.crash_or_oor==np.maximum(df.crash,df.out_of_road)).all()
 assert np.isfinite(df.completion).all()
stats=cal.groupby(['planner','rule','threshold'])[['crash_vehicle','crash_or_oor','arrive_dest','brake_steps','steps']].sum().reset_index()
stats['B']=stats.brake_steps/stats.steps*100
stats['g']=stats.rule.str.extract(r'([a-z]+)')
assert len(res['comparisons'])==6
rng=np.random.default_rng(20270517)
w=rng.multinomial(30,[1/30]*30,size=20000)
def p_exact(delta):
 # two groups of 15 seeds, exact absolute-tail count via sorted signed sums
 def signs(x):
  y=np.array([0])
  for v in x:y=np.r_[y+v,y-v]
  return np.sort(y)
 a,b=signs(delta[:15]),signs(delta[15:])
 t=abs(delta.sum())
 if t==0:return 1.
 return (np.searchsorted(b,-t-a,'right')+len(b)-np.searchsorted(b,t-a,'left')).sum()/2**30
P=[]
for row in res['comparisons']:
 m=row['model'];a,b=row['front'],row['now']
 pool=stats[stats.planner==m]
 t={'idm':1.7,'bc':1.3,'ppo':10}[m]
 if row['mode']=='best':
  win=pool[pool.threshold.mul(2).mod(1)==0].sort_values(['crash_vehicle','crash_or_oor','arrive_dest','B','threshold'],ascending=[True,True,False,True,True]).groupby('g').first()
  assert [a,b]==list(win.rule)
 else:
  pairs=pool[pool.g=='front'].merge(pool[pool.g=='now'],how='cross')
  pairs['gap']=abs(pairs.B_x-pairs.B_y)
  pairs['err']=np.maximum(abs(pairs.B_x-t),abs(pairs.B_y-t))
  pairs['max']=pairs[['gap','err']].max(axis=1)
  win=pairs.sort_values(['max','gap','err','threshold_x','threshold_y']).iloc[0]
  assert [a,b]==[win.rule_x,win.rule_y] and row['cal_pass']==bool(win['max']<=.1*t)
 def arm(rule):return held[(held.planner==m)&(held.rule==rule)].set_index(keys).sort_index()
 A,C=arm(a),arm(b)
 assert A.index.equals(C.index) and len(A)==270
 X,Y=[x.groupby(level='seed').sum(numeric_only=True) for x in (A,C)]
 for k in ['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step']:
  d=(Y[k]-X[k]).to_numpy()
  assert row[k]['front']==X[k].sum() and row[k]['now']==Y[k].sum()
  assert np.allclose(row[k]['ci95'],np.quantile((w*d).sum(1)/2.7,[.025,.975]))
  assert np.isclose(row[k]['diff_pp'],d.sum()/2.7)
  if k=='crash_vehicle':P.append(p_exact(d));assert abs(P[-1]-row['p'])<1e-10
 def B(x):return 100*w.dot(x.brake_steps)/w.dot(x.steps)
 ci=np.quantile(B(Y)-B(X),[.025,.975])
 assert np.allclose(ci,row['B_ci95'])
 if row['mode']=='matched':assert row['match_supported']==bool(row['cal_pass'] and np.max(abs(ci))<.1*t)
adj=np.empty(6);order=np.argsort(P)
adj[order]=np.minimum(1,np.maximum.accumulate(np.sort(P)*np.arange(6,0,-1)))
assert np.allclose(adj,[x['holm6'] for x in res['comparisons']])
print('Independent checks OK',len(held),len(cal),adj)
