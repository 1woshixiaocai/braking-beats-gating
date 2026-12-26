"""Post hoc paired grid sensitivity. Run via launch.sh. No new tuning."""
import supplement as s
from pathlib import Path
import sys,json,os,zipfile,hashlib
import numpy as np
from paired import pflip,holm
from supplement import check,st,sha,store,lock,read,validate,M,TEST,CELLS
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'paired_run'
s.R=OUT
def load(name):
    return json.loads((ROOT/name).read_text(encoding='utf8'))
def plan():
    for n,h in load('manifest.json').items():check(sha(ROOT/n)==h,'Input changed: '+n)
    check(sha(st.MODEL)==st.MODEL_SHA,'bc')
    prev=load('expanded.json');latest=load('frozen.json')
    low={m:[prev[m][a]['best'] for a in ['front','now']] for m in M}
    high={m:latest[m]['best'] for m in M}
    past=s.configs(latest)
    extra={m:sorted(set(low[m])-set(past[m])) for m in M}
    check(extra=={'idm':['front65'],'bc':['front65','now50'],'ppo':['front65','now65']},extra)
    old=validate(read(ROOT/'held.csv'),past,TEST)
    check(len(old)==3240,'historical test')
    keep=[x for x in old if x['rule'] in set(low[x['planner']]+high[x['planner']])]
    check(len(keep)==1620,'reused')
    return dict(protocol='Post hoc paired sensitivity; no retuning; same seed/map/density, not identical trajectories',
        low=low,high=high,run=extra,seeds=list(TEST),reused=len(keep),new=1350,hash=sha(ROOT/'manifest.json'),
        outcome='(NOW-FRONT at 10 m grid) minus (NOW-FRONT at 6.5 m grid); V Holm over 3 planners',
        bootstrap=20000,rng=20270517),keep
def analyse(spec,keep,rows):
    validate(rows,spec['run'],TEST)
    both=keep+rows
    validate(both,{m:sorted(set(spec['low'][m]+spec['high'][m])) for m in M},TEST)
    idx={(x['planner'],x['rule'],x['seed'],x['map'],x['density']):x for x in both}
    check(len(idx)==2970,'joined shape')
    w=np.random.default_rng(spec['rng']).multinomial(30,[1/30]*30,size=spec['bootstrap'])
    results=[];clusters=[]
    for m in M:
        rules=spec['low'][m]+spec['high'][m]
        def totals(k):
            return np.array([[sum(idx[m,a,i,g,d][k] for g,d in CELLS) for i in TEST] for a in rules],dtype=np.int64)
        for key in ['crash_vehicle','crash_or_oor','out_of_road','arrive_dest','brake_steps']:
            mat=totals(key)
            if key=='brake_steps':
                n=totals('steps')
                rate=100*mat.sum(1)/n.sum(1)
                draws=100*(mat@w.T)/(n@w.T)
            else:
                rate=100*mat.sum(1)/270
                draws=100*(mat@w.T)/270
            dif=lambda a:a[3]-a[2]-a[1]+a[0]
            ci=np.percentile(dif(draws),[2.5,97.5])
            y=dict(planner=m,outcome=key if key!='brake_steps' else 'brake_share',F65=rate[0],N65=rate[1],
                   F100=rate[2],N100=rate[3],gap65=rate[1]-rate[0],gap100=rate[3]-rate[2],
                   change_pp=dif(rate),lo=ci[0],hi=ci[1],p=None,holm3=None)
            if key=='crash_vehicle':
                delta=dif(mat)
                y['p']=float(pflip(delta))
                for j,seed in enumerate(TEST):
                    clusters.append(dict(planner=m,seed=seed,front65=int(mat[0,j]),now65=int(mat[1,j]),
                        front100=int(mat[2,j]),now100=int(mat[3,j]),contrast_change=int(delta[j])))
                check(abs(delta.sum()*100/270-y['change_pp'])<1e-9,'contrast')
            results.append(y)
    main=[x for x in results if x['p'] is not None]
    for y,p in zip(main,holm([x['p'] for x in main])):y['holm3']=float(p)
    return results,clusters
def verify():
    spec,keep=plan()
    lock(OUT/'locked.json',spec,True)
    hashes=json.loads((OUT/'hashes.json').read_text())
    for n in ['locked.json','new.csv','summary.csv','clusters.csv','stats.json','environment.json']:
        check(sha(OUT/n)==hashes[n],n)
    stats,clusters=analyse(spec,keep,read(OUT/'new.csv'))
    saved=json.loads((OUT/'stats.json').read_text())
    check(len(saved)==len(stats)==15,'size')
    for a,b in zip(stats,saved):
        for k,v in a.items():
            check(v==b[k] if v is None or isinstance(v,str) else np.isclose(v,b[k],atol=1e-9,rtol=0),k)
    check(read(OUT/'clusters.csv')==[{k:str(v) for k,v in x.items()} for x in clusters],'seed counts')
    check(read(OUT/'summary.csv')==[{k:str(v) if v is not None else '' for k,v in x.items()} for x in saved],'summary')
    print('Verified 1350 new and 1620 reused episodes, 90 paired seed contrasts.')
def finish(spec,keep,rows):
    stats,clusters=analyse(spec,keep,rows)
    st.export(stats,OUT/'summary.csv');st.export(clusters,OUT/'clusters.csv')
    store(OUT/'stats.json',stats)
    store(OUT/'hashes.json',{x.name:sha(x) for x in OUT.iterdir() if x.is_file() and x.suffix in ['.csv','.json'] and x.name!='hashes.json'})
    verify()
    dst=OUT.parent/'paired_1350_results.zip'
    tmp=dst.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ['locked.json','new.csv','summary.csv','clusters.csv','stats.json','environment.json','hashes.json']:
            z.write(OUT/n,'paired_run/'+n)
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,'zip')
    tmp.replace(dst)
    print('SHA256',sha(dst),dst.name)
def main():
    check(__debug__,'Do not use -O')
    mode=sys.argv[1]
    spec,keep=plan()
    if mode=='plan':print(json.dumps(spec,indent=2));return
    if mode=='verify':verify();return
    check(mode in ['smoke','run'],'mode')
    import importlib.metadata as md
    env={p:md.version(p) for p in ['metadrive-simulator','numpy','scikit-learn','panda3d','gymnasium','scipy']}
    expected=load('reference_env.json')['packages']
    check(env==expected,(expected,env))
    workers=int(os.getenv('WORKERS','16'));check(1<=workers<=64,'workers')
    OUT.mkdir(exist_ok=True)
    lock(OUT/'locked.json',spec)
    lock(OUT/'environment.json',dict(packages=env,python=sys.version))
    # A real new cell doubles as the serial warm-up. Cached for the full stage.
    s.init_worker()
    folder=OUT/'new';(folder/'raw').mkdir(exist_ok=True,parents=True)
    for m in M:
        s.f.job((folder,m,'X',.3,510,spec['run'][m]))
    print('Warm-up: 5 of the 1350 cells cached')
    if mode=='run':
        rows=s.stage('new',spec['run'],TEST,workers=workers)
        finish(spec,keep,rows)
if __name__=='__main__':main()
