"""Fixed protocol. All rates and margins in percentage points."""
import os,sys,json,csv,hashlib,time,zipfile,itertools,math
from pathlib import Path
from collections import defaultdict
import fair as f
import study as st
import numpy as np
from paired import pflip,holm
ROOT=st.ROOT
R=ROOT/'runs_extra'
M=('idm','bc','ppo')
A=('front','now')
CAL=range(360,370)
TEST=range(510,540)
TARGET=dict(idm=1.7,bc=1.3,ppo=10.)
CELLS=f.cells
def check(ok,msg):
    if not ok:raise ValueError(str(msg))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def store(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,indent=2),encoding='utf8')
    tmp.replace(path)
def lock(path,obj,readonly=False):
    if path.exists():check(json.loads(path.read_text())==obj,'Lock mismatch: '+str(path))
    else:
        check(not readonly,'Missing lock '+str(path))
        store(path,obj)
def grid(ds):
    return {m:[a+str(i) for a in A for i in ds] for m in M}
OLD=grid(range(20,66,5))
NEW=grid(range(70,101,5))
def read(path):
    with path.open(newline='',encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def validate(rows,conf,seeds,cells=CELLS):
    expected={(m,r,s,g,d) for m in M for r in conf[m] for s in seeds for g,d in cells}
    check(len(rows)==len(expected),('count',len(rows),len(expected)))
    for x in rows:
        for k in (*st.FLAGS,'steps','seed','brake_steps','trigger_steps','crash_or_oor','brake_onsets','added_brake_steps','changed_steps','terminated','truncated','cap_reached'):
            x[k]=int(str(x[k]))
        for k in ('density','threshold','steering','completion','elapsed_s','distance_m'):
            x[k]=float(x[k]);check(math.isfinite(x[k]),k)
        r=x['rule']
        key=(x['planner'],r,x['seed'],x['map'],x['density'])
        check(x['block_ids'].endswith(x['map']),key)
        check(key in expected,('duplicate/unplanned',key));expected.remove(key)
        n=x['steps']
        check(x['threshold']==int(r[5:] if r.startswith('front') else r[3:])/10 and x['steering']==.5,key)
        check(0<=x['brake_onsets']<=x['brake_steps']<=x['trigger_steps']<=n<=600 and n>=1,key)
        check(0<=x['added_brake_steps']<=x['brake_steps'] and 0<=x['changed_steps']<=n,key)
        check(x['elapsed_s']==n/10 and x['cap_reached']==int(n==600) and (x['terminated'] or x['truncated'] or n==600),key)
        check(all(x[k] in (0,1) for k in (*st.FLAGS,'terminated','truncated')),key)
        check(x['crash']==max(x[k] for k in st.FLAGS[1:6]) and x['crash_or_oor']==max(x['crash'],x['out_of_road']),key)
    check(not expected,'missing cells')
    return rows
def history():
    return validate([x for name in ('tune','extra') for x in read(ROOT/(name+'.csv')) if x['rule'].startswith(A)],OLD,CAL)
def scores(rows):
    groups=defaultdict(list)
    for x in rows:groups[x['planner'],x['rule']].append(x)
    out={}
    for (m,r),g in sorted(groups.items()):
        check(len(g)==90,r)
        total=lambda k:sum(x[k] for x in g)
        out[m,r]=dict(planner=m,rule=r,d=g[0]['threshold'],V=total('crash_vehicle'),U=total('crash_or_oor'),
                      arrivals=total('arrive_dest'),B=100*total('brake_steps')/total('steps'))
    return out
def candidates(S,m,a):
    return [v for (p,r),v in S.items() if p==m and r.startswith(a)]
def loss(x):
    return x['V'],x['U'],-x['arrivals'],x['B'],x['d']
def match(S,m):
    t=TARGET[m]
    def dist(pair):
        x,y=pair
        gap=abs(x['B']-y['B'])
        err=max(abs(x['B']-t),abs(y['B']-t))
        return max(gap,err),gap,err,x['d'],y['d']
    pair=min(itertools.product(*(candidates(S,m,a) for a in A)),key=dist)
    return pair,dist(pair)[0]/t
def refine(S):
    out={m:[] for m in M}
    for m in M:
        if match(S,m)[1]<=.05:continue
        for a in A:
            options=candidates(S,m,a)
            l,h=bracket(options,TARGET[m])
            out[m].extend(a+str(i) for i in range(l+1,h))
    return out
def bracket(options,t):
    v=sorted(options,key=lambda x:x['d'])
    def cost(pair):
        x,y=pair
        return (int((x['B']-t)*(y['B']-t)>0),abs(x['B']-t)+abs(y['B']-t),x['d'])
    x,y=min(zip(v,v[1:]),key=cost)
    return round(x['d']*10),round(y['d']*10)
def select(S,F):
    result={}
    for m in M:
        best=[min(candidates(S,m,a),key=loss) for a in A]
        pair,error=match(F,m)
        result[m]=dict(best=[x['rule'] for x in best],matched=[x['rule'] for x in pair],
            upper_hit=[x['rule'] for x in best if x['d']==10],target=TARGET[m],
            match_B=[x['B'] for x in pair],cal_pass=bool(error<=.10))
    return result
def configs(sel):
    return {m:sorted(set(sel[m]['best']+sel[m]['matched'])) for m in M}
def analyse(rows,sel):
    validate(rows,configs(sel),TEST)
    z=defaultdict(list)
    for x in sorted(rows,key=lambda x:(x['seed'],x['map'],x['density'])):z[x['planner'],x['rule']].append(x)
    w=np.random.default_rng(20270517).multinomial(30,[1/30]*30,size=20000)
    report=[]
    for mode in ('best','matched'):
        for m in M:
            left,right=sel[m][mode]
            def totals(r,k):return np.array([x[k] for x in z[m,r]]).reshape(30,9).sum(1)
            info=dict(model=m,mode=mode,front=left,now=right,upper_hit=sel[m]['upper_hit'])
            def burden(r):
                b,n=totals(r,'brake_steps'),totals(r,'steps')
                return 100*b.sum()/n.sum(),100*(w@b)/(w@n)
            b0,boot0=burden(left);b1,boot1=burden(right)
            ci=np.percentile(boot1-boot0,[2.5,97.5])
            margin=.1*TARGET[m]
            info.update(B_front=b0,B_now=b1,B_diff=b1-b0,B_ci95=ci.tolist(),margin_pp=margin,
                cal_pass=sel[m]['cal_pass'] if mode=='matched' else None,
                match_supported=bool(sel[m]['cal_pass'] and min(ci)>-margin and max(ci)<margin) if mode=='matched' else None)
            for k in ('crash_vehicle','crash_or_oor','out_of_road','arrive_dest','max_step'):
                u,v=totals(left,k),totals(right,k)
                info[k]=dict(front=int(u.sum()),now=int(v.sum()),diff_pp=float((v-u).sum()*100/270),
                    ci95=np.percentile(w@(v-u)*100/270,[2.5,97.5]).tolist())
                if k=='crash_vehicle':info['p']=float(pflip(v-u))
            report.append(info)
    for x,p in zip(report,holm([x['p'] for x in report])):x['holm6']=float(p)
    return report
def init_worker():
    for a in A:
        for i in range(20,101):
            st.RULES[a+str(i)]=(a,.5,i/10)
def stage(name,conf,seeds,cells=CELLS,workers=1):
    folder=R/name
    (folder/'raw').mkdir(parents=True,exist_ok=True)
    tasks=[(folder,m,g,d,s,conf[m][i:i+4]) for s in seeds for g,d in cells for m in M for i in range(0,len(conf[m]),4)]
    size=sum(len(t[-1]) for t in tasks)
    rows=[];start=time.monotonic()
    if tasks:
        if workers==1:
            init_worker()
            for task in tasks:rows.extend(f.job(task))
        else:
            with st.mp.get_context('spawn').Pool(min(workers,len(tasks)),initializer=init_worker,maxtasksperchild=14) as pool:
                for part in pool.imap_unordered(f.job,tasks):
                    rows.extend(part)
                    if len(rows)%100<len(part):print(name,len(rows),'/',size,'seconds',round(time.monotonic()-start),flush=True)
    validate(rows,conf,seeds,cells)
    rows.sort(key=lambda x:tuple(x[k] for k in ('planner','map','density','seed','rule')))
    if rows:st.export(rows,R/(name+'.csv'))
    print('DONE',name,len(rows),flush=True)
    return rows
def audit_inputs():
    files=json.loads((ROOT/'manifest.json').read_text())
    for name,h in files.items():
        check(sha(ROOT/name)==h,'changed input: '+name)
    check(sha(st.MODEL)==st.MODEL_SHA,'BC hash')
    return sha(ROOT/'manifest.json')
SMOKE=grid([70,100])
def pipeline(run=False,workers=1):
    ident=audit_inputs()
    old=history()
    R.mkdir(exist_ok=True)
    lock(R/'protocol.json',dict(manifest=ident,cal=list(CAL),test=list(TEST),targets=TARGET,
         new=NEW,match_margin_relative=.10,refine_trigger=.05,bootstrap=20000,bootstrap_seed=20270517,
         primary='NOW minus FRONT vehicle collision, Holm across 6, seed clusters',upper_m=10),not run)
    def get(name,config,seeds,cells=CELLS):
        if run:return stage(name,config,seeds,cells,workers)
        file=R/(name+'.csv')
        return validate(read(file) if file.exists() else [],config,seeds,cells)
    get('smoke',SMOKE,[903],[('X',.3)])
    extra=get('wide',NEW,CAL)
    coarse=scores(old+extra)
    fine=refine(coarse)
    lock(R/'fine_plan.json',fine,not run)
    local=get('fine',fine,CAL)
    S=scores(old+extra+local)
    choice=select(coarse,S)
    lock(R/'frozen.json',choice,not run)
    test=get('held',configs(choice),TEST)
    report=analyse(test,choice)
    result=dict(cal_reused=len(old),wide=len(extra),fine=len(local),held=len(test),smoke=12,
        unique_new_excluding_smoke=len(extra)+len(local)+len(test),comparisons=report)
    if run:
        st.export(list(S.values()),R/'calibration.csv')
        store(R/'results.json',result)
        summary=[]
        for x in report:
            v=x['crash_vehicle']
            summary.append(dict(planner=x['model'],objective=x['mode'],front=x['front'],now=x['now'],
                V_front=v['front'],V_now=v['now'],delta_pp=v['diff_pp'],lo=v['ci95'][0],hi=v['ci95'][1],
                holm6=x['holm6'],B_front=x['B_front'],B_now=x['B_now'],B_lo=x['B_ci95'][0],B_hi=x['B_ci95'][1],
                matched=x['match_supported'],upper_hit=' '.join(x['upper_hit'])))
        st.export(summary,R/'summary.csv')
        store(R/'checksums.json',{p.name:sha(p) for p in R.iterdir() if p.is_file() and p.suffix in ('.csv','.json','.txt') and p.name!='checksums.json'})
    else:
        for n,h in json.loads((R/'checksums.json').read_text()).items():check(sha(R/n)==h,n)
        other=json.loads((R/'results.json').read_text())
        for x,y in zip(report,other['comparisons']):
            for key in ['holm6','p','B_diff','B_ci95','B_front','B_now','match_supported','crash_vehicle','crash_or_oor','arrive_dest','out_of_road','max_step']:
                if isinstance(x[key],dict):
                    for k in x[key]:check(np.allclose(x[key][k],y[key][k],rtol=0,atol=1e-9),k)
                else:check(x[key]==y[key] or np.allclose(x[key],y[key],rtol=0,atol=1e-9),key)
        check(len(other['comparisons'])==6,'report length')
        check({k:v for k,v in result.items() if k!='comparisons'}=={k:v for k,v in other.items() if k!='comparisons'},'stage size')
        print('VERIFIED',result['unique_new_excluding_smoke'],'unique + 12 smoke')
    return result
def archive():
    pipeline(False)
    dst=ROOT/'results_extra.zip'
    tmp=dst.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(R.iterdir()):
            if p.is_file() and p.suffix in ('.csv','.json','.txt'):z.write(p,'runs_extra/'+p.name)
        z.write(ROOT/'manifest.json','manifest.json')
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,'zip CRC')
    tmp.replace(dst)
    print('SHA256' if ROOT==st.ROOT else 'SELFTEST temporary archive',sha(dst),dst)
def main():
    check(__debug__,'Do not disable assertions')
    audit_inputs()
    mode=sys.argv[1]
    if mode=='verify':pipeline(False);return
    if mode=='plan':
        h=history();s=scores(h)
        print('Historical calibration only:',len(h),select(s,s),refine(s));return
    check(mode in ('run','smoke'),'run | smoke | plan | verify')
    workers=int(os.getenv('WORKERS','12'))
    check(1<=workers<=64,'WORKERS')
    import importlib.metadata as md
    check(md.version('metadrive-simulator')=='0.4.3','MetaDrive')
    R.mkdir(exist_ok=True)
    lock(R/'environment.json',dict(python=sys.version,manifest=audit_inputs(),packages={n:md.version(n) for n in ['numpy','scikit-learn','metadrive-simulator','panda3d','gymnasium','scipy']}))
    # Serial warmup avoids concurrent asset download by spawned workers.
    stage('smoke',SMOKE,[903],[('X',.3)],1)
    if mode=='run':
        pipeline(True,workers)
        archive()
if __name__=='__main__':main()
