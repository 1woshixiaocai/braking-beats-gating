import pandas as pd,numpy as np
from pathlib import Path
x=pd.read_csv(Path(__file__).resolve().parent/'pairs.csv')
assert len(x)==540 and x.prefix_ok_pair.all()
t=x[x.replay_group_F=='FL'].copy()
for gate in 'FN':
 t[gate]=t['match_'+gate].eq('same').astype(int)
 t['other'+gate]=t['crash_vehicle_'+gate]-t[gate]
 assert not ((t['match_'+gate]=='unresolved') & (t['crash_vehicle_'+gate]==1)).any()
B=np.random.default_rng(2027).integers(0,30,(20000,30))
for u,h in [('F','N'),('otherF','otherN'),('crash_vehicle_F','crash_vehicle_N')]:
 m=t.groupby('seed').agg(n=(u,'size'),a=(u,'sum'),b=(h,'sum')).reindex(range(330,360),fill_value=0).to_numpy()
 n,j,k=m[B].sum(axis=1).T
 l,f,g=(m.sum(axis=0)-m).T
 loo=100*(g-f)/l
 print(u,t[u].sum(),t[h].sum(),100*(t[h]-t[u]).mean(),np.percentile(100*(k-j)/n,[2.5,97.5]),'leave-one-seed-out',loo.min(),loo.max())
print(pd.crosstab(t.match_F.where(t.crash_vehicle_F==1,'none'),t.match_N.where(t.crash_vehicle_N==1,'none')))
for side in ['F','N']:
 assert t.loc[t[side]==1,'delay_s_'+side].notna().all()
for op in ['early','late']:
 for side in ['F','N']:
  ok=t['delay_s_'+side].le(1.2)
  t[op+side]=(t[side].eq(1)&(ok if op=='early' else ~ok)).astype(int)
 z=t.groupby('seed').agg(n=('F','size'),f=(op+'F','sum'),h=(op+'N','sum')).reindex(range(330,360),fill_value=0).to_numpy()
 n,j,k=z[B].sum(axis=1).T
 print(op,z.sum(0),100*(z[:,2]-z[:,1]).sum()/165,np.percentile(100*(k-j)/n,[2.5,97.5]))
print(t[(t.F==1)&(t.crash_vehicle_N==0)].groupby(['arrive_dest_N','crash_or_oor_N','max_step_N']).size())
print(t[t.F==1].groupby(['match_N','crash_vehicle_N']).size())
