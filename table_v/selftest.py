"""No simulator or external calls. Replayed rows never enter production outputs."""
import copy, tempfile, os
from pathlib import Path
import supplement as p

def rejected(fn):
    try:fn()
    except (ValueError,KeyError,AssertionError):return
    raise RuntimeError('invalid input was accepted')
def main():
    p.audit_inputs()
    rows=p.history()
    s=p.scores(rows)
    assert [p.select(s,s)[m]['best'] for m in p.M]==[['front65','now45'],['front65','now50'],['front65','now65']]
    assert len(p.refine(s)['ppo'])==8
    assert p.pflip([1,1,1])==.25
    assert p.np.allclose(p.holm([.01,.04,.03]),[.03,.06,.06])
    assert p.np.isfinite(p.f.PPO().predict(p.np.zeros(259))[0]).all()
    rejected(lambda:p.validate(rows[:-1],p.OLD,p.CAL))
    rejected(lambda:p.validate([rows[1]]+rows[1:],p.OLD,p.CAL))
    rejected(lambda:p.validate([dict(rows[0],brake_steps=1000)]+rows[1:],p.OLD,p.CAL))
    # Exercise the same worker registration, without loading a simulator.
    p.init_worker()
    assert p.st.RULES['front100']==('front',.5,10.)
    assert p.st.RULES['now31']==('now',.5,3.1)
    replay={(x['planner'],x['rule'],x['map'],x['density'],x['seed']):x for x in rows}
    def mock(task):
        folder,m,g,d,seed,rules=task
        out=[]
        for r in rules:
            a=next(a for a in p.A if r.startswith(a))
            k=int(r[len(a):])
            near=max(20,min(65,round(k/5)*5))
            ref=replay[m,a+str(near),g,d,360+seed%10]
            out.append(dict(ref,rule=r,threshold=k/10,seed=seed))
        return out
    old=p.R,p.f.job,p.ROOT
    import io,contextlib
    with tempfile.TemporaryDirectory(dir=p.ROOT) as tmp, contextlib.redirect_stdout(io.StringIO()):
        try:
            p.R=Path(tmp)/"runs_extra"
            p.f.job=mock
            result=p.pipeline(True,1)
            assert result['wide']==3780 and len(result['comparisons'])==6
            assert result['fine']==720
            p.pipeline(False)
            p.pipeline(True,1)
            # Exercise return archive generation using only the isolated scratch tree.
            import shutil,zipfile
            base=p.ROOT
            for n in [*p.json.loads((base/'manifest.json').read_text()),'manifest.json']:
                target=Path(tmp)/n
                target.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(base/n,target)
            p.ROOT=Path(tmp)
            p.archive()
            with zipfile.ZipFile(p.ROOT/'results_extra.zip') as z:
                assert 'runs_extra/summary.csv' in z.namelist()
            bad=p.R/'held.csv'
            bad.write_bytes(bad.read_bytes()+b'\n')
            rejected(lambda:p.pipeline(False))
            rejected(lambda:p.lock(p.R/'frozen.json',{}))
        finally:p.R,p.f.job,p.ROOT=old
    print('PASS offline replay only. No new simulation data.')
if __name__=='__main__':main()
