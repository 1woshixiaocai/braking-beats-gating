"""Independent follow-up fixed after partial exploratory IDM results on seeds 300--329.
Run from the study directory with .venv/bin/python validate_gate.py.
No search, no retuning. Test present vs closest bearing on the same target,
d=3.5 m, gain 0.5. Primary family: two vehicle collision comparisons (one
per planner) on seeds 330--359, 9 cells per seed. All-alert is a reference,
not a noninferiority test. Additional descriptive STS uses 300--329.
"""
import bearing as be
import study as st
import os,itertools,hashlib,json,zipfile
import numpy as np
def instrument(pos,heading,speed,op,ov,action,params,mode):
    if mode=='brake_only':
        # Also log the two labels, but use the all-alert action.
        be.capture(pos,heading,speed,op,ov,action,params,'gate_pass')
        return be.original_instrument(pos,heading,speed,op,ov,action,params,mode)
    return be.capture(pos,heading,speed,op,ov,action,params,mode)
st.instrument=instrument
def main():
    root=st.ROOT/'runs'/'validation'
    (root/'raw').mkdir(exist_ok=True,parents=True)
    jobs=list(itertools.product(('idm','bc'),('SSS','X','C'),(.1,.3,.5),('front05','now05','all05')))
    extra=list(itertools.product(('idm','bc'),('STS',),(.1,.3,.5),('now05',)))
    tasks=[(root,j,list(range(330,360))) for j in jobs]+[(root,j,list(range(300,330))) for j in extra]
    protocol=dict(parent=st.digest(),sha256=hashlib.sha256((st.ROOT/'validate_gate.py').read_bytes()).hexdigest(),
       bearing=hashlib.sha256((st.ROOT/'bearing.py').read_bytes()).hexdigest(),primary='now05 minus front05, vehicle crash, 330:359, Holm across IDM and BC-200; all05 and STS descriptive')
    p=root/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    p.write_text(json.dumps(protocol,indent=2))
    with st.mp.get_context('spawn').Pool(int(os.environ.get('WORKERS','5')),maxtasksperchild=3) as pool:
        for i,_ in enumerate(pool.imap_unordered(st.worker,tasks),1):print('validation',i,len(tasks),flush=True)
    rows=[st.readrow(root,j,s) for _,j,seeds in tasks for s in seeds]
    assert len(rows)==1800
    st.export(rows[:1620],root/'episodes.csv')
    st.export(rows[1620:],root/'junction_now.csv')
    tests=[]
    for plan in ('idm','bc'):
        def counts(rule):
            return np.array([sum(r['crash_vehicle'] for r in rows if r['planner']==plan and r['seed']==s and r['rule']==rule) for s in range(330,360)])
        x=counts('now05')-counts('front05')
        xx=np.random.default_rng(2027).integers(0,30,(20000,30))
        l,h=np.percentile(x[xx].mean(axis=1)*100/9,[2.5,97.5])
        tests.append(dict(planner=plan,delta_pp=x.mean()*100/9,lo=l,hi=h,p=st.pflip(x)))
    for row,v in zip(tests,st.holm([t['p'] for t in tests])):row['holm']=v
    st.export(tests,root/'tests.csv')
    with zipfile.ZipFile(st.ROOT/'return_validation.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in [root/'episodes.csv',root/'junction_now.csv',root/'tests.csv',p,st.ROOT/'validate_gate.py',st.ROOT/'bearing.py']:
            z.write(f,f.relative_to(st.ROOT))
    (root/'COMPLETE').write_text(st.digest())
if __name__=='__main__':main()

