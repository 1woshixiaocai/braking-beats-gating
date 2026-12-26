"""Isolated synthetic fixture from held-out data, never an experimental result."""
import tempfile,contextlib,io
from pathlib import Path
import same as x
import numpy as np
def reject(fn):
    try:fn()
    except (ValueError,AssertionError):return
    raise AssertionError('Accepted invalid data')
def test():
    spec,keep=x.plan()
    assert spec['new']==1350
    with tempfile.TemporaryDirectory(dir=x.ROOT) as temp,contextlib.redirect_stdout(io.StringIO()):
        x.OUT=Path(temp)/'paired_run';x.OUT.mkdir()
        x.s.R=x.OUT
        x.store(x.OUT/'locked.json',spec)
        x.store(x.OUT/'environment.json',{'mock':True})
        def mimic(task):
            folder,m,g,d,i,arms=task
            rows=[]
            for a in arms:
                source=spec['high'][m][int(a.startswith('now'))]
                h=ref[m,source,i,g,d]
                rows.append(dict(h,rule=a,threshold=int(a[-2:])/10))
            return rows
        ref={(h['planner'],h['rule'],h['seed'],h['map'],h['density']):h for h in keep}
        x.s.f.job=mimic
        rows=x.s.stage('new',spec['run'],x.TEST,workers=1)
        stats,_=x.analyse(spec,keep,rows)
        assert all(abs(z['change_pp'])<1e-10 and z['p'] in [1,None] for z in stats)
        reject(lambda:x.analyse(spec,keep,rows[:-1]))
        reject(lambda:x.analyse(spec,keep,rows[1:]+[rows[1]]))
        reject(lambda:x.analyse(spec,keep,[dict(rows[0],seed=349)]+rows[1:]))
        # Put a collision in one additional low-grid FRONT cell.
        a=next(v for v in rows if v['planner']=='idm' and v['crash_vehicle']==0)
        a.update(crash_vehicle=1,crash=1,crash_or_oor=1)
        stats,_=x.analyse(spec,keep,rows)
        assert np.isclose(stats[0]['change_pp'],100/270)
        x.st.export(rows,x.OUT/'new.csv')
        x.finish(spec,keep,rows)
        (x.OUT/'new.csv').write_bytes(b'invalid')
        reject(x.verify)
    print('PASS isolated offline fixtures. No new simulator runs.')
if __name__=='__main__':test()
