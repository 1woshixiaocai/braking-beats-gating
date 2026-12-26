from pathlib import Path
import numpy as np,pandas as pd
x=pd.read_csv(Path(__file__).resolve().parent/'pairs.csv')
assert len(x)==540 and x.prefix_ok_pair.all() and not x.duplicated(['planner','map','density','seed']).any()
t=x[x.replay_group_F=='FL'].copy()
assert (t.target_index_F==t.target_index_N).all() and (t.decision_s_F==t.decision_s_N).all()
for gate in ['F','N']:
 assert not ((t['match_'+gate]=='unresolved') & (t['crash_vehicle_'+gate]==1)).any()
 t[gate]=t['match_'+gate].eq('same').astype(int)
print(pd.crosstab(t.F,t.N))
print(t.groupby(['crash_vehicle_F','crash_vehicle_N'])[['F','N']].sum())
B=np.random.default_rng(2027).integers(0,30,(20000,30))
for pl,a in [('both',t),*t.groupby('planner')]:
 z=a.groupby('seed').agg(n=('F','size'),f=('F','sum'),n2=('N','sum')).reindex(range(330,360),fill_value=0).to_numpy()
 m,f,n=z[B].sum(axis=1).T
 print(pl,len(a),a.F.sum(),a.N.sum(),(a.N-a.F).mean()*100,np.percentile(100*(n-f)/m,[2.5,97.5]))
print(t[(t.F==1)&(t.crash_vehicle_N==0)].delay_s_F.describe())

for gate in ['F','N']:
 print(gate, t['crash_vehicle_'+gate].sum(),(t['crash_vehicle_'+gate]-t[gate]).sum())
 assert (t['crash_vehicle_'+gate]-t[gate]).sum()==23
print(pd.crosstab(t.match_F.where(t.crash_vehicle_F==1,'none'),t.match_N.where(t.crash_vehicle_N==1,'none')))
print(np.__version__,pd.__version__)

assert len(t)==165 and t.F.sum()==53 and t.N.sum()==15
assert int((t.F-t.N).sum())==38
assert all(t['crash_vehicle_'+g].sum()-t[g].sum()==23 for g in ['F','N'])
assert (x.original_vehicle_F!=x.crash_vehicle_F).sum()+(x.original_vehicle_N!=x.crash_vehicle_N).sum()==28
