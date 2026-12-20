"""Sensitivity to resetting the simulator. No change to primary analyses.
Reuse the independent follow-up seeds. Rebuild the environment on every
episode with start_seed=s and num_scenarios=1. Never pool with original runs.
"""
import validate_gate
import study as st
import itertools,json,hashlib,os,zipfile
def task(job):
    root,j,seeds=job
    for s in seeds:st.worker((root,j,[s]))
    return j
def main():
    root=st.ROOT/'runs'/'fresh'
    (root/'raw').mkdir(exist_ok=True,parents=True)
    jobs=list(itertools.product(('idm','bc'),('SSS','X','C'),(.1,.3,.5),('front05','now05','all05')))
    tasks=[(root,j,list(range(i,i+5))) for i in range(330,360,5) for j in jobs]
    protocol=dict(parent=st.digest(),**{k:hashlib.sha256((st.ROOT/k).read_bytes()).hexdigest() for k in ['fresh.py','bearing.py','validate_gate.py']})
    p=root/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    p.write_text(json.dumps(protocol,indent=2))
    with st.mp.get_context('spawn').Pool(int(os.environ.get('WORKERS','5')),maxtasksperchild=6) as pool:
        for i,j in enumerate(pool.imap_unordered(task,tasks),1):print('sensitivity',i,len(tasks),j,flush=True)
    rows=[st.readrow(root,j,s) for _,j,seeds in tasks for s in seeds]
    assert len(rows)==1620
    st.export(rows,root/'episodes.csv')
    with zipfile.ZipFile(st.ROOT/'return_fresh.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in [root/'episodes.csv',p,st.ROOT/'fresh.py',st.ROOT/'validate_gate.py',st.ROOT/'bearing.py']:
            z.write(f,f.relative_to(st.ROOT))
    (root/'COMPLETE').write_text(st.digest())
if __name__=='__main__':main()

