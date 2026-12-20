"""Analyze downloaded experiments independently. Run from this directory.
Python 3.12, numpy 1.26, pandas 2.2, matplotlib. No simulator dependency.
All arm differences use seed-matched scenario cells. The two primary rule
contrasts per planner are fixed in the server's study.py. All remaining
comparisons, diagnostics and burden curves are exploratory.
"""
from pathlib import Path
from collections import Counter
import sys, json, csv
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
DATA=P.parent/'data'
OUT=P/'results'
OUT.mkdir(exist_ok=True)
A=['base','all05','front05','all10','front10','rass','ttc','cpa']
M=['idm','bc']
nm={'idm':'IDM','bc':'BC-200'}
Y=['crash_vehicle','crash','out_of_road','crash_or_oor','arrive_dest','max_step']
key=['planner','seed','map','density','rule']
rng=np.random.default_rng(2027)
B=rng.integers(0,30,(20000,30))
def load(stage):
    f=DATA/stage/'episodes.csv'
    t=pd.read_csv(f)
    rules=A
    maps=['X','SSS','C']
    if stage=='junction':maps=['STS']
    if stage=='bearing':rules=['front05','now05']
    if stage=='burden':rules=[r+'05' if d==35 else r+'_m'+str(d) for r in ['all','front'] for d in range(20,51,5)]
    if stage in ('validation','fresh'):rules=['front05','now05','all05']
    seeds=range(330,360) if stage in ('validation','fresh') else range(300,330)
    expect=pd.MultiIndex.from_product([M,seeds,maps,[.1,.3,.5],rules],names=key)
    assert not t.duplicated(key).any()
    assert set(t.set_index(key).index)==set(expect)
    assert t[Y].isin([0,1]).all().all() and np.isfinite(t[['steps','completion','elapsed_s']]).all().all()
    assert ((t.steps>0)&(t.steps<=600)&(t.elapsed_s==t.steps/10)).all()
    assert (t.crash==t[['crash_vehicle','crash_object','crash_sidewalk','crash_building','crash_human']].max(axis=1)).all()
    assert (t.crash_or_oor==t[['crash','out_of_road']].max(axis=1)).all()
    assert (t.block_ids=='I'+t['map']).all()
    assert (t.added_brake_steps<=t.brake_steps).all()
    assert (t.brake_steps<=t.trigger_steps).all()
    assert (t.trigger_steps<=t.steps).all()
    print('Verified',stage,len(t),'rows',int(t.steps.sum()),'decisions')
    return t.sort_values(key).reset_index(drop=True)
def check_events(t):
    for r in t[t['map']=='X'].itertuples():
        assert r.zone_boxes>0
        items=json.loads(r.zone_events)
        if not items:assert pd.isna(r.entry_s)
        occ,overlap,last=0,0,0
        active=set()
        entries=[];exits=[]
        for ts,k,ev in items+[[r.elapsed_s,'LAST','stop']]:
            i=int(round(10*ts));assert last<=i<=r.steps
            if 'E' in active:
                occ+=i-last
                if len(active)>1:overlap+=i-last
            last=i
            if ev=='in':
                assert k not in active
                active.add(k)
                if k=='E':entries.append(ts)
            elif ev=='out':
                assert k in active
                active.remove(k)
                if k=='E':exits.append(ts)
        assert occ==r.zone_samples and overlap==r.overlap_samples
        assert (entries and entries[0]==r.entry_s) or (not entries and pd.isna(r.entry_s))
        assert (exits and exits[0]==r.exit_s) or (not exits and pd.isna(r.exit_s))
def exact(x):
    # Convolve the +/- empirical magnitudes, including zeros.
    d=np.array([1.])
    for v in abs(x.astype(int)):
        d=(np.pad(d,(2*v,0))+np.pad(d,(0,2*v)))/2
    return d[np.abs(np.arange(len(d))-len(d)//2)>=abs(x.sum())].sum()
def ci(v):
    y=v[B].mean(axis=1)
    return [v.mean(),*np.quantile(y,[.025,.975])]
def select(t,m,r):
    return t[(t.planner==m)&(t.rule==r)].set_index(['seed','map','density']).sort_index()
def paired(t,m,a,b,y):
    l,r=select(t,m,a),select(t,m,b)
    assert l.index.equals(r.index)
    v=l[y]-r[y]
    sums=v.groupby('seed').sum().to_numpy()
    assert len(sums)==30
    return [m,a,b,y,len(v),int((v<0).sum()),int((v>0).sum()),*ci(sums*3000./len(v)),exact(sums)]
def summarize(t,stage):
    rows=[]
    for (m,r),a in t.groupby(['planner','rule']):
        rows.append([m,r,len(a),*a[Y].sum(),a.completion.mean()*100,
          100*a.brake_steps.sum()/a.steps.sum(),100*a.added_brake_steps.sum()/a.steps.sum(),
          100*a.changed_steps.sum()/a.steps.sum(),a.steps.mean(),a.threshold.iloc[0]])
    f=pd.DataFrame(rows,columns=['planner','rule','n',*Y,'completion_pct','brake_pct','added_brake_pct','changed_pct','steps','margin'])
    f.to_csv(OUT/(stage+'_results.csv'),index=False)
    return f
def verify_tests(t,stage):
    tests=pd.read_csv(DATA/stage/'paired.csv')
    for i,r in tests.iterrows():
        calc=paired(t,r.planner,r.A,r.B,r.metric)
        assert np.allclose(calc[-4:],r[['delta_pp','lo_pp','hi_pp','p']].astype(float).values,atol=1e-9)
    if stage=='core':
        four=tests[tests.holm_primary.notna()].sort_values('p')
        assert len(four)==4
        assert set(zip(four.A,four.B))=={('all05','front05'),('all10','front10')}
        assert (four.metric=='crash_vehicle').all()
        assert np.allclose(four.holm_primary,np.minimum(1,np.maximum.accumulate(four.p.values*np.arange(4,0,-1))),atol=1.e-12)
    print('Reproduced all',len(tests),'paired results from episode flags')
def compare_rep(t,u,labels):
    vs=[*Y,'steps','trigger_steps','brake_steps','zone_samples','entry_s','completion']
    for m in M:
        for r in labels:
            l,h=select(t,m,r),select(u,m,r)
            assert l.index.equals(h.index)
            print('replicate',m,r,len(l),'differing rows by field:',{k:int((~np.isclose(l[k],h[k],equal_nan=True)).sum()) for k in vs if not np.allclose(l[k],h[k],equal_nan=True)})
def xdata(t):
    t=t[t['map']=='X']
    s=[]
    for m in M:
        for a in A:
            v=select(t,m,a)
            base=select(t,m,'base')
            c=v.entry_s.notna()
            z=c & base.entry_s.notna()
            dt=(v.entry_s-base.entry_s)[z]
            x=v.first_trigger_s
            s.append(dict(planner=m,rule=a,n=len(v),vehicle=v.crash_vehicle.sum(),entered=c.sum(),
                no_entry=(~c).sum(),alerts=x.notna().sum(),pre=(x<v.entry_s).sum(),inside=(v.first_trigger_inside==1).sum(),
                no_entry_with_alert=(x.notna()&~c).sum(),after_exit=(x>=v.exit_s).sum(),
                both=z.sum(),later=(dt>0).sum(),earlier=(dt<0).sum(),equal=(dt==0).sum(),
                mean_shift=dt.mean(),median_shift=dt.median(),mean_occupancy=v.zone_samples.mean()*.1,
                mean_overlap=v.overlap_samples.mean()*.1))
    pd.DataFrame(s).to_csv(OUT/'timing.csv',index=False)
def bearing(u,prefix=""):
    flags=[];diag=[];mis=[]
    for m in M:
        a,b=select(u,m,'now05'),select(u,m,'front05')
        for y in Y:flags.append(paired(u,m,'now05','front05',y))
        for ix,x in b.iterrows():
            h=json.loads(x.alert_log);g=json.loads(a.loc[ix].alert_log)
            assert len(h)==x.trigger_steps
            mis.append([m,*ix,bool(h),bool(g),np.isclose(x.first_trigger_s,a.loc[ix].first_trigger_s,equal_nan=True),
                (not g and not h) or (bool(h) and bool(g) and np.allclose(h[0][:4],g[0][:4]) and x.first_trigger_s==a.loc[ix].first_trigger_s)])
            if not h:
                continue
            first=h[0]
            match=bool(g and h[0][4:6]==g[0][4:6] and np.allclose(first[:4],g[0][:4]) and x.first_trigger_s==a.loc[ix].first_trigger_s)
            k,d,now,late,f1,f2,fw,side,vf,vs,ego=first
            diag.append([m,*ix,match,k,d,now,late,f1,f2,fw,side,vf,vs,ego,int(a.loc[ix].crash_vehicle),int(x.crash_vehicle)])
    pd.DataFrame(mis,columns=['planner','seed','map','density','has_front','has_now','time_equal','first_equal']).to_csv(OUT/(prefix+'matching.csv'),index=False)
    pd.DataFrame(diag,columns=['planner','seed','map','density','first_match','step','d','now','late','now_class','late_class','forward','lateral','vf','vs','ego','now_crash','late_crash']).to_csv(OUT/(prefix+'first_alerts.csv'),index=False)
    report(flags,prefix+'bearing_paired')
def report(flags,name):
    pd.DataFrame(flags,columns=['planner','A','B','metric','n','A_only_zero','B_only_zero','delta_pp','lo','hi','p']).to_csv(OUT/(name+'.csv'),index=False)
def main():
    core=load('core')
    check_events(core)
    summarize(core,'core')
    verify_tests(core,'core')
    xdata(core)
    for stage in ['junction','bearing','validation','fresh','burden']:
        if not (DATA/stage/'episodes.csv').is_file(): continue
        t=load(stage)
        check_events(t)
        summarize(t,stage)
        if stage=='junction':verify_tests(t,stage)
        elif stage=='validation':
            bearing(t,'holdout_')
            tests=pd.read_csv(DATA/stage/'tests.csv').sort_values('p')
            assert np.allclose(tests.holm,np.minimum(1,np.maximum.accumulate(tests.p.values*[2,1])),atol=1e-12)
            rows=[]
            for m in M:
                for a,b in [('now05','front05'),('all05','now05'),('all05','front05')]:
                    for y in Y:
                        r=paired(t,m,a,b,y)
                        rows.append(r)
                        if a=='now05' and y=='crash_vehicle':
                            assert np.allclose(r[-4:],tests[tests.planner==m][['delta_pp','lo','hi','p']].values[0],atol=1e-11)
            report(rows,'holdout')
            addition=pd.read_csv(DATA/stage/'junction_now.csv')
            assert len(addition)==180 and set(addition['map'])=={'STS'} and set(addition.rule)=={'now05'} and not addition.duplicated(key).any()
            j=pd.concat([load('junction'),addition])
            summarize(j,'junction_extended')
            report([paired(j,m,'now05',b,y) for m in M for b in ['front05','all05'] for y in Y],'junction_extra')
        elif stage=='fresh':
            bearing(t,'fresh_')
            report([paired(t,m,a,b,y) for m in M for a,b in [('now05','front05'),('all05','now05'),('all05','front05')] for y in Y],'fresh_paired')
        elif stage=='bearing':
            compare_rep(core,t,['front05'])
            bearing(t)
        else:
            compare_rep(core,t,['front05','all05'])
            flags=[]
            for m in M:
                for d in range(20,51,5):
                    suffix='05' if d==35 else '_m'+str(d)
                    for k in Y:flags.append(paired(t,m,'all'+suffix,'front'+suffix,k))
            report(flags,'burden_paired')
if __name__=='__main__':main()

