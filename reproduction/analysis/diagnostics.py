"""Additional consistency, geometry, timing and leave-one-seed-out checks.
Run check.py first. Python assertions must be enabled.
"""
from pathlib import Path
import json, hashlib, sys, math
import numpy as np
import pandas as pd
from check import P,DATA,OUT,M,Y,key,select,ci,exact,check_events
assert __debug__
S=P.parent/'server'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def label(x):return 'F' if abs(x)<45 else ('L' if abs(x)<135 else 'R')
def validate(t):
    q=0
    for r in t.itertuples():
        log=json.loads(r.alert_log)
        assert len(log)==r.trigger_steps
        q+=len(log)
        assert bool(log)==pd.notna(r.first_trigger_s)
        if log:assert abs(r.first_trigger_beta-log[0][2 if r.rule=='now05' else 3])<1e-8
        brakes=0
        for k,d,now,late,f1,f2,x,y,vx,vy,v in log:
            assert 1<=k<=12 and 0<=d<3.5 and abs(now)<=180 and abs(late)<=180
            assert label(now)==f1 and label(late)==f2
            if math.hypot(x,y)>1e-10:
                assert abs((math.degrees(math.atan2(y,x))-now+180)%360-180)<1e-7
            brakes+=int(r.rule=='all05' or (r.rule=='now05' and f1=='F') or (r.rule=='front05' and f2=='F'))
        assert brakes==r.brake_steps
    return q
def geometry(prefix):
    t=pd.read_csv(OUT/(prefix+'first_alerts.csv'))
    dt=t.step*.1
    x=t.forward+(t.vf-t.ego)*dt
    y=t.lateral+t.vs*dt
    t['straight_beta']=np.degrees(np.arctan2(y,x))
    t['straight_class']=t.straight_beta.map(label)
    t['straight_dist']=np.hypot(x,y)
    t['endpoint']=(t.step==12).astype(int)
    t['cv_lateral']=(t.straight_class=='L').astype(int)
    t['cv_lateral_close']=((t.straight_class=='L')&(t.straight_dist<3.5)).astype(int)
    t.to_csv(OUT/(prefix+'geometry.csv'),index=False)
    counts=t.groupby(['planner','now_class','late_class']).agg(n=('step','size'),endpoint=('endpoint','sum'),
                   cv_lateral=('cv_lateral','sum'),cv_lateral_close=('cv_lateral_close','sum')).reset_index()
    counts.to_csv(OUT/(prefix+'sectors.csv'),index=False)
    if prefix=='fresh_':
        assert t.first_match.all()
        t.groupby(['planner','now_class','late_class']).agg(n=('seed','size'),now=('now_crash','sum'),front=('late_crash','sum')).to_csv(OUT/'fresh_subgroups.csv')
    mis=pd.read_csv(OUT/(prefix+'matching.csv'))
    info=mis.groupby('planner').agg(n=('seed','size'),has_front=('has_front','sum'),has_now=('has_now','sum'),same_time=('time_equal','sum'),same_time_and_geometry=('first_equal','sum'))
    info.to_csv(OUT/(prefix+'pairing_check.csv'))
def timing(t):
    x=t[t['map']=='X']
    rows=[]
    for m in M:
        a=select(x,m,'all05')
        b=select(x,m,'base')
        pre=b.first_trigger_s<b.entry_s
        inside=b.first_trigger_inside==1
        assert not (pre&inside).any()
        for what,mask in [('pre',pre),('inside',inside),('other',~(pre|inside)),('total',pre|~pre)]:
            group=pd.concat([b[mask],a[mask]])
            for r,g in group.groupby('rule'):
                rows.append([m,what,r,len(g),g.crash_vehicle.sum(),g.entry_s.notna().sum(),g.exit_s.notna().sum(),g.zone_samples.mean()*.1,g.overlap_samples.mean()*.1])
    pd.DataFrame(rows,columns=['planner','group','rule','n','V','entered','exited','observed_s','shared_s']).to_csv(OUT/'entry_groups.csv',index=False)
def main():
    h=hashlib.sha256()
    for f in [S/'study.py',S/'paired.py',*sorted((S/'rass').glob('*.py'))]:h.update(f.read_bytes())
    code=h.hexdigest()
    plan=['core','junction','bearing','validation','fresh','burden']
    totals=[];robust=[];dose=[];maps=[];burden=[];effect=[];compare=[]
    for stage in plan:
        path=DATA/stage
        if not (path/'episodes.csv').is_file():continue
        manifest=json.loads((path/'manifest.json').read_text())
        if 'code' in manifest:
            assert code==manifest['code'] and sha(S/'models/bc_large.pkl')==manifest['model']
        else:
            assert code==manifest['parent']
            for f in {'bearing':['bearing.py'],'validation':['validate_gate.py','bearing.py'],'fresh':['fresh.py','bearing.py','validate_gate.py']}[stage]:
                k=f if stage=='fresh' else ('bearing' if stage=='validation' and f=='bearing.py' else 'sha256')
                assert sha(S/f)==manifest[k]
        t=pd.read_csv(path/'episodes.csv')
        if stage=='validation':
            j=pd.read_csv(path/'junction_now.csv')
            assert set(j.set_index(key).index)==set((m,s,'STS',d,'now05') for m in M for s in range(300,330) for d in [.1,.3,.5])
            assert (j.block_ids=='ISTS').all() and j[Y].isin([0,1]).all().all()
            assert (j.crash_or_oor==j[['crash','out_of_road']].max(axis=1)).all()
            assert (j.crash==j[['crash_vehicle','crash_object','crash_sidewalk','crash_building','crash_human']].max(axis=1)).all()
            totals.append(['junction_now',len(j),j.steps.sum(),validate(j)])
        q=None
        if 'alert_log' in t.columns:
            q=validate(t)
            geometry(dict(bearing='',validation='holdout_',fresh='fresh_')[stage])
        totals.append([stage,len(t),t.steps.sum(),q])
        if stage=='core':timing(t)
        for (m,r),v in t.groupby(['planner','rule']):
            dose.append([stage,m,r,len(v),v.steps.sum(),v.brake_steps.sum(),v.added_brake_steps.sum(),v.brake_onsets.sum(),v.distance_m.sum()/1000,1000*v.brake_onsets.sum()/v.distance_m.sum(),v.brake_steps.mean()*.1,(v.brake_steps/v.steps).mean()*100])
        for m in M:
            if stage=='core':
                def diff(a,b):return select(t,m,a).crash_vehicle-select(t,m,b).crash_vehicle
                x=(diff('all05','front05')-diff('all10','front10')).groupby('seed').sum().to_numpy()
                effect.append([m,*ci(100*x/9),exact(x)])
            if stage=='fresh':
                a=pd.read_csv(DATA/'validation'/'episodes.csv')
                for k in ['now05','front05','all05']:
                    u=select(a,m,k)
                    w=select(t,m,k)
                    compare.append([m,k,len(w),*[(u[y]!=w[y]).sum() for y in Y+['steps']]])
            arms={'core':[('all05','front05'),('all10','front10')],'junction':[('all05','front05')],'bearing':[('now05','front05')],'validation':[('now05','front05'),('all05','now05')],'fresh':[('now05','front05'),('all05','now05')],'burden':[]}
            for a,b in arms[stage]:
                l=select(t,m,a);r=select(t,m,b)
                x=l.crash_vehicle-r.crash_vehicle
                v=x.groupby('seed').mean().values
                loo=(v.sum()-v)*100/(len(v)-1)
                robust.append([stage,m,a,b,*ci(100*v),loo.min(),loo.max(),(v<0).sum(),(v==0).sum(),(v>0).sum(),(x<0).sum(),(x>0).sum()])
                for k in sorted(t['map'].unique()):
                    h=l.index.get_level_values('map')==k
                    a1=l[h].crash_vehicle;b1=r[h].crash_vehicle
                    maps.append([stage,m,a,b,k,len(a1),a1.sum(),b1.sum(),*ci((a1-b1).groupby('seed').mean().values*100)])
            if stage=='burden':
                for d in range(20,51,5):
                    suffix='05' if d==35 else '_m'+str(d)
                    for prefix in ['all','front']:
                        l=select(t,m,prefix+suffix)
                        burden.append([m,prefix,d/10,len(l),l.crash_vehicle.sum(),l.crash_or_oor.sum(),l.arrive_dest.sum(),l.max_step.sum(),100*l.brake_steps.sum()/l.steps.sum(),1000*l.brake_onsets.sum()/l.distance_m.sum()])
    def save(name,rows,header):
        if not rows:return
        s=pd.DataFrame(rows,columns=header.split())
        s.to_csv(OUT/(name+'.csv'),index=False)
        return s
    save('interactions',effect,'planner estimate lo hi p')
    save('reset_comparison',compare,'planner arm n '+' '.join(Y)+' steps')
    save('dose',dose,'stage planner arm n steps brake added onsets km onsets_km s_per_drive mean_drive_pct')
    save('influence',robust,'stage planner A B estimate lo hi loo_min loo_max seeds_neg seeds_tie seeds_pos B_only A_only')
    save('by_map',maps,'stage planner A B map n V_A V_B estimate lo hi')
    save('sweep',burden,'planner rule threshold n V U arrivals timeout B onsets_km')
    f=save('counts',totals,'stage episodes decisions alerts_checked')
    if len(totals)==7:assert f.episodes.sum()==17820
    print(f.to_string(index=False))
    print('Total excluding smoke',int(f.episodes.sum()),int(f.decisions.sum()))
if __name__=='__main__':main()

