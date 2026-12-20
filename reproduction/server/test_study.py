"""Deterministic offline tests. Synthetic rows never enter runs/."""
from study import *
from rass.supervisor import SupervisorParams
from tempfile import TemporaryDirectory
import types
def check():
    p=SupervisorParams()
    # crossing car reaches (5,0) at the same instant as ego
    assert cpa([0,0],0.,5.,[[5,-5]],[[0,5]],1.2)<1e-9
    assert cpa([0,0],0.,5.,[[5,-5]],[[0,5]],.1)>4.
    assert cpa([0,0],0.,5.,[],[],1.)==float('inf')
    assert cpa([0,0],0.,5.,[[2,0]],[[5,0]],1.2)==2
    for a in [.5,1.]:
        p.steer_atten=a
        b,log=instrument([0,0],0,1,[[0,2]],[[0,0]],[.4,.2],p,'brake_only')
        assert b==[a*.4,-1.] and log['altered_brake']==1
        g,info=instrument([0,0],0,1,[[0,2]],[[0,0]],[.4,.2],p,'gate_pass')
        assert g==[.4,.2] and not info['applied']
    assert pflip([1,1,1])==.25 and pflip([0,0])==1.
    assert np.allclose(holm([.02,.01,.7]),[.04,.03,.7])
    z=np.array([[0,0,3,4],[4,4,6,6]])
    assert inside(z,[1,1]) and not inside(z,[3.1,1])
    # Synthetic complete grid for the export and resume paths.
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'raw').mkdir()
        for stage in ['core','smoke','junction','burden']:
            jobs,seeds=design(stage)
            print(stage,len(jobs)*len(seeds),'planned episodes')
            if stage!='core':continue
            for j in jobs:
                for s in seeds:
                    r=dict(zip(['planner','map','density','rule'],j))
                    r.update({k:0 for k in FLAGS})
                    r.update(seed=s,steps=50,distance_m=20,brake_steps=1,added_brake_steps=1,
                             changed_steps=1,brake_onsets=1,completion=0.3,elapsed_s=5,entry_s=None,
                             first_trigger_s=None,overlap_samples=0,crash_or_oor=0)
                    cached(root,j,s).write_text(json.dumps(r))
            analyse(stage,root)
            assert len((root/'episodes.csv').read_text().splitlines())==4321
            assert len((root/'paired.csv').read_text().splitlines())==109
            assert len((root/'timing_X.csv').read_text().splitlines())==19
    print('OFFLINE TESTS PASSED. No simulator episodes run by tests.')
def check_episode():
    import rass.env_utils as eu
    import study
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    agent=NS(position=np.array([-1.,1.]))
    other=NS(position=np.array([1.,1.]),id='A')
    tick=iter([1,2,3])
    pol=NS(STEP_INFO={},get_step_info=lambda:pol.STEP_INFO)
    def step(_):
        i=next(tick)
        agent.position=np.array([float(i),1.])
        if i==2:other.position=np.array([1.,4.])
        _,si=instrument([-1,1],0.,1.,[[1,1]],[[0,0]],[0.,.2],SupervisorParams(),'brake_only')
        pol.STEP_INFO.update(si)
        result={k:False for k in FLAGS}
        result.update(route_completion=.5,crash=i==3,crash_sidewalk=i==3,out_of_road=i==3)
        return None,None,i==3,False,result
    env=NS(reset=lambda seed:None,current_seed=305,config=dict(physics_world_step_size=.02,decision_repeat=5),
           current_map=NS(blocks=[NS(ID='I'),NS(ID='X')]),agent=agent,step=step)
    with patch.object(eu,'_vehicle_objects',return_value=[other]),patch.object(study,'region',return_value=np.array([[0,0,2.5,2]])):
        r=episode(env,pol,305,('idm','X',.3,'all05'))
        assert r['entry_s']==.1 and r['exit_s']==.3 and r['zone_samples']==2 and r['overlap_samples']==1
        assert r['first_trigger_inside']==0 and r['first_brake_s']==0.
        assert (r['crash'],r['crash_vehicle'],r['crash_or_oor'])==(1,0,1)
        assert r['first_crash_s']==.3
        json.dumps(r,allow_nan=False)
    print('Mock episode, overlap and flag tests passed')

if __name__=='__main__':check_episode();check()

