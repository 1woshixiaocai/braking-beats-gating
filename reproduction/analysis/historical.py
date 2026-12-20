"""Extract the archived 3.5 m test subset from revision 6193717 and
rebuild Table I. Run with a repo path or just verify the supplied subset.
"""
from pathlib import Path
import csv,sys,itertools
import pandas as pd
P=Path(__file__).resolve().parent
out=P.parent/'data'/'archive_6193717.csv'
defs=[('IDM','idm'),('CT','ct'),('BC-20','bc'),('BC-200','bclarge'),('PPO','ppo')]
arms={}
for label,k in defs:
    for arm in ['Base','All','RASS']:
        id=k if arm=='Base' else k+('_brake' if arm=='All' else '_rass')+('_d' if k in ['idm','ct','bc'] else '')+'35'
        arms[id]=(label,arm)
cols=['method','map','seed','density','split','collision','crash_vehicle','out_of_road','arrive_dest','max_step','steps']
if len(sys.argv)>1:
    data=[]
    for f in sorted((Path(sys.argv[1])/'results').glob('*/*__*.csv')):
        with f.open(encoding='utf-8-sig') as fp:
            for r in csv.DictReader(fp):
                if r['split']=='test' and r['method'] in arms:
                    data.append({c:r[c] for c in cols})
    assert len(data)==4050
    pd.DataFrame(data).to_csv(out,index=False)
t=pd.read_csv(out)
keys=['method','map','density','seed']
assert len(t)==4050 and not t.duplicated(keys).any()
assert set(t.set_index(keys).index)==set(itertools.product(arms,['SSS','X','C'],[.1,.3,.5],range(20,50)))
assert (t.split=='test').all()
res=[]
for k,(planner,rule) in arms.items():
    v=t[t.method==k]
    res.append([planner,rule,len(v),v.collision.sum(),v.crash_vehicle.sum()])
z=pd.DataFrame(res,columns=['planner','rule','n','any_crash','vehicle'])
z.to_csv(P/'results'/'archive_counts.csv',index=False)
print(z.to_string(index=False))
