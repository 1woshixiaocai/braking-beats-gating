"""Exploratory audit of first gate disagreements. Run from table_vi."""
from pathlib import Path
import sys,json,math
import pandas as pd
root=Path(__file__).resolve().parent
data=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'reproduction/data/fresh/episodes.csv'
dest=Path(sys.argv[2]) if len(sys.argv)>2 else root/'analysis'
dest.mkdir(parents=True,exist_ok=True)
t=pd.read_csv(data)
keys=['planner','seed','map','density']
def arm(k):return t[t.rule==k].set_index(keys,verify_integrity=True).sort_index()
a,b=arm('front05'),arm('now05')
assert a.index.equals(b.index) and len(a)==540
def first(h):return next((j for j,z in enumerate(h) if (z[4]=='F')!=(z[5]=='F')),None)
def project(g,y,vx,vy,v):
    # Keep this target, recompute all 12 distances, break ties by earliest sample.
    samples=[]
    for j in range(1,13):
        xj=g+(vx-v)*(j/10)
        yj=y+vy*(j/10)
        samples.append((math.hypot(xj,yj),j,abs(math.degrees(math.atan2(yj,xj)))))
    r,k,angle=min(samples)
    return k,r,angle,int(r<3.5 and 45<=angle<135)
rows=[]
for key,u in a.iterrows():
    z=b.loc[key]
    h,j=json.loads(u.alert_log),json.loads(z.alert_log)
    ix=first(h)
    assert ix==first(j)
    end=None if ix is None else ix+1
    assert h[:end]==j[:end]
    rec=dict(zip(keys,key))
    rec.update(group='same',front_only=int(u.crash_vehicle>z.crash_vehicle),now_only=int(z.crash_vehicle>u.crash_vehicle),both=int(u.crash_vehicle and z.crash_vehicle))
    if ix is not None:
        k,r,cur,pred,c1,c2,g,y,vx,vy,v=h[ix]
        assert r<3.5 and abs(math.degrees(math.atan2(y,g))-cur)<1e-6
        k2,r2,ang,ok=project(g,y,vx,vy,v)
        rec.update(group=c1+c2,alert_number=ix+1,endpoint=int(k==12),step=k,r=r,beta0=cur,beta_star=pred,
                   straight_step=k2,straight_r=r2,straight_abs_angle=ang,straight_lateral_alert=ok)
    rows.append(rec)
x=pd.DataFrame(rows)
x.to_csv(dest/'geometry_pairs.csv',index=False)
for group in [['planner','group'],['group','endpoint'],['group','straight_lateral_alert'],['group','endpoint','straight_lateral_alert']]:
    f=x.groupby(group,dropna=False).agg(pairs=('seed','size'),front_only=('front_only','sum'),now_only=('now_only','sum'),both=('both','sum'))
    print(f.to_string())
    f.to_csv(dest/('by_'+'_'.join(group)+'.csv'))
