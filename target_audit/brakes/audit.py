"""Audit key estimates independently by bisection over raw episode sums."""
import csv, math
from pathlib import Path
d=Path(__file__).resolve().parent
def load(n):
 with (d/n).open(encoding='utf8') as h:return list(csv.DictReader(h))
calib=load('calibration.csv'); held=load('held.csv')
params=load('parameters.csv'); estimates=load('estimates.csv')
def near(x,y):
 assert math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-8), (x,y)
def fit(rules,table):
 rows=[[q for q in table if q['rule']==rule] for rule in rules]
 assert len({len(t) for t in rows})==1
 assert all(len(t) in (90,135,270) for t in rows)
 return [{k:sum(int(v[k]) for v in t)/len(t) for k in ['steps','brake_steps','crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step'] if k in t[0]} for t in rows]
def mix(lo,hi,p):return {k:(1-p)*lo[k]+p*hi[k] for k in lo}
def rate(a):return 100*a['brake_steps']/a['steps']
def bisect(lo,hi,target):
 a,b=0,1
 for _ in range(70):
  mid=(a+b)/2
  if rate(mix(lo,hi,mid))<target:a=mid
  else:b=mid
 return (a+b)/2
count=0
for q in params:
 planner=q['planner']
 design=q['design']
 train=[r for r in (calib if design=='calibrated' else held) if r['planner']==planner and (design!='split' or int(r['seed'])<525)]
 test=[r for r in held if r['planner']==planner and (design!='split' or int(r['seed'])>=525)]
 rules=sorted(set(v['rule'] for v in test),key=lambda r:(r[:1],int(r.lstrip('frontw'))))
 assert len(rules)==4
 s=fit(rules,train);z=fit(rules,test)
 lower=max(rate(s[0]),rate(s[2])); upper=min(rate(s[1]),rate(s[3]))
 target=lower+float(q['fraction'])*(upper-lower)
 near(q['target'],target)
 for i,gate in [(0,'Front'),(2,'Now')]:
  p=bisect(s[i],s[i+1],target)
  near(q['prob_high_'+gate[0]],p)
  a=mix(z[i],z[i+1],p)
  m={'B_pp':rate(a),'brake_steps':a['brake_steps'],'steps':a['steps']}
  for key,name in zip(['V_pp','U_pp','O_pp','A_pp','T_pp'],['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step']):
   m[key]=100*a[name]
  for e in estimates:
   if e['planner']==planner and e['design']==design and e['fraction']==q['fraction'] and e['metric'] in m:
    near(m[e['metric']],e[gate])
    near(float(e['Now'])-float(e['Front']),e['delta'])
    count+=1
assert count==21*2*8
print('Bisection audit passed:',count,'rule/setting/metric estimates')
