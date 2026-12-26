from pathlib import Path
import numpy as np,pandas as pd,json,sys
pkg=Path(sys.argv[1]);u=Path(sys.argv[2]);r=pkg/'runs_extra'
cal=pd.concat([pd.read_csv(p) for p in [pkg/'tune.csv',pkg/'extra.csv',r/'wide.csv']])
cal=cal[cal.rule.str.startswith(('front','now'))]
assert len(cal)==9180
held=pd.read_csv(r/'held.csv')
frozen=json.loads((r/'frozen.json').read_text())
w=np.random.default_rng(20261226).multinomial(10,[.1]*10,10000)
rows=[]
for m in ['idm','bc','ppo']:
 for i,a in enumerate(['front','now']):
  c=cal[(cal.planner==m)&cal.rule.str.startswith(a)]
  def z(k):return w@c.pivot_table(index='seed',columns='threshold',values=k,aggfunc='sum').values
  V,U,A,B=z('crash_vehicle'),z('crash_or_oor'),z('arrive_dest'),100*z('brake_steps')/z('steps')
  ds=np.arange(2,10.1,.5)
  choice=ds[np.lexsort((np.tile(ds,(len(w),1)),B,-A,U,V),axis=1)[:,0]]
  d=float(frozen[m]['best'][i][len(a):])/10
  rows.append([m,a,d,100*np.mean(choice==d),100*np.mean(choice==10),100*np.mean(choice>6.5),*np.quantile(choice,[.025,.975])])
b=pd.DataFrame(rows,columns='model gate selected repeat_pct ceiling_pct above65_pct q025 q975'.split())
b.to_csv(u/'selection.csv',index=False);print(b.to_string(index=False))
w=np.random.default_rng(20270517).multinomial(30,[1/30]*30,20000)
rows=[]
for m in ['idm','bc','ppo']:
 a,b=[held[(held.planner==m)&(held.rule==rule)].groupby('seed').sum(numeric_only=True) for rule in frozen[m]['matched']]
 for k in ['steps','brake_steps','added_brake_steps','brake_onsets','out_of_road','crash_vehicle','crash_or_oor']:
  scale=100 if k in ['out_of_road','crash_vehicle','crash_or_oor'] else 1
  d=(b[k]-a[k]).to_numpy()
  rows.append([m,k,a[k].sum()*scale/270,b[k].sum()*scale/270,*np.percentile((w@d)*scale/270,[2.5,97.5])])
h=pd.DataFrame(rows,columns='model metric front now diff_low diff_high'.split())
h.to_csv(u/'secondary.csv',index=False);print(h.round(3).to_string(index=False))
