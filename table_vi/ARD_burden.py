from pathlib import Path
import sys,pandas as pd,numpy as np
base=Path(sys.argv[1]);out=Path(sys.argv[2])
df=pd.concat([pd.read_csv(base/'held.csv'),pd.read_csv(base/'paired_run/new.csv')])
ix=['seed','map','density']
rows=[];deltas=[]
w=np.random.default_rng(20261226).multinomial(30,[1/30]*30,20000)
for m,rules in [('idm',['front65','now45','front80','now45']),('bc',['front65','now50','front100','now95']),('ppo',['front65','now65','front100','now70'])]:
 arms=[df[(df.planner==m)&(df.rule==arm)].set_index(ix).sort_index() for arm in rules]
 assert all(len(a)==270 and a.index.is_unique and arms[0].index.equals(a.index) for a in arms)
 for arm,a in zip(rules,arms):
  rows.append([m,arm,*[int(a[k].sum()) for k in ['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step','cap_reached']],int(((a.max_step==1)|(a.cap_reached==1)).sum()),a.brake_steps.mean(),a.brake_onsets.mean(),a.steps.mean(),a.distance_m.mean(),(a.steps*a.steps).mean()])
 for i in range(2):
  for k in ['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step','cap_reached','brake_steps','brake_onsets','steps','distance_m']:
   x=(arms[i+2][k]-arms[i][k]).groupby(level='seed').sum().values
   scale=1 if k in ['brake_steps','brake_onsets','steps','distance_m'] else 100
   deltas.append([m,rules[i],rules[i+2],k,x.sum()*scale/270,*np.quantile(w.dot(x)*scale/270,[.025,.975])])
v=pd.DataFrame(rows,columns='model arm V U O A max_step cap_reached union mean_brake_steps mean_onsets mean_steps distance_m mean_square_steps'.split()).drop(columns='mean_square_steps')
z=pd.DataFrame(deltas,columns='model low high outcome difference lo hi'.split())
print(v[v.model=='ppo'].round(2).to_string(index=False));print(z[z.low.eq('front65')&z.model.eq('ppo')].round(2).to_string(index=False))
v.to_csv(out/'ARD_burden.csv',index=False);z.to_csv(out/'ARD_grid_change.csv',index=False)
