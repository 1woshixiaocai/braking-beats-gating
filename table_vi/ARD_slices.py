from pathlib import Path
import sys,pandas as pd,numpy as np
p=Path(sys.argv[1])
df=pd.concat([pd.read_csv(p/'held.csv'),pd.read_csv(p/'paired_run/new.csv')])
ix=['seed','map','density']
results=[]
for m,rules in [('idm',['front65','now45','front80','now45']),('bc',['front65','now50','front100','now95']),('ppo',['front65','now65','front100','now70'])]:
 arms=[df[(df.planner==m)&(df.rule==r)].set_index(ix).sort_index() for r in rules]
 assert all(len(a)==270 and a.index.is_unique and a.index.equals(arms[0].index) for a in arms)
 if m=='ppo':
  a,b=arms[:2]
  print('earliest trigger missing or timing mismatch at equal 6.5m',sum(a.first_trigger_s.fillna(-1)!=b.first_trigger_s.fillna(-1)))
 for k in ['crash_vehicle','crash_or_oor','arrive_dest','out_of_road']:
  t=pd.concat([a[k] for a in arms],axis=1)
  t.columns=['front_low','now_low','front_high','now_high']
  t['change']=t.now_high-t.front_high-t.now_low+t.front_low
  for var in ['map','density']:
   g=t.groupby(level=var).sum()
   for name,x in g.iterrows():results.append([m,k,var,name,*list(x),x.change/90*100])
  if k=='crash_vehicle':
   print(m,t.groupby(level='map').sum().to_string())
   if m=='ppo':
    samples=np.random.default_rng(20261226).multinomial(30,[1/30]*30,20000)
    rec=[]
    for excl in ['SSS','C','X']:
     sub=t[t.index.get_level_values('map')!=excl]
     vals=sub.groupby(level='seed').change.sum().values
     ci=np.quantile((samples@vals)*100/180,[.025,.975])
     rec.append([excl,100*vals.sum()/180,*ci])
    loo=pd.DataFrame(rec,columns=['excluded_map','change_pp','lo','hi'])
    print(loo)
    loo.to_csv(Path(sys.argv[2])/'ARD_omit_map.csv',index=False)
   print('density changes',t.groupby(level='density').sum().change.tolist())
out=pd.DataFrame(results,columns=['model','outcome','slice','group',*t.columns,'change_pp'])
out.to_csv(Path(sys.argv[2])/'ARD_slices.csv',index=False)
