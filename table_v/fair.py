"""Freeze before simulation. Selection never uses test outcomes."""
import study as st
from rass.supervisor import rollout_risk,clip_action
import math,os,json,hashlib,zipfile,itertools,sys
import numpy as np
R=st.ROOT/'runs/fair'
models=['idm','bc','ppo']
arms=['front','now','all','mpc']
cells=list(itertools.product(['SSS','X','C'],[.1,.3,.5]))
grid=list(range(20,51,5))
actor=st.ROOT/'actor.npz'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(actor)=='20fab91a9805d6dc3acd87ddd2bdbc8118d712f803259dba8ab9a160c04dbabb'
class PPO:
 def __init__(self):
    with np.load(actor) as p:self.layers=[(p['w'+str(i)],p['b'+str(i)]) for i in range(3)]
 def predict(self,x,deterministic=True):
    for i,(w,b) in enumerate(self.layers):
        x=w@x+b
        if i<2:x=np.tanh(x)
    return x.clip(-1,1),None
for a,d in itertools.product(arms,grid):st.RULES[a+str(d)]=(a,.5,d/10)
def action(pos,h,s,p,v,u,q,mode):
    u=clip_action(u)
    r,b,i,k=rollout_risk(pos,h,s,p,v,*u,q)
    active=r<q.d_safe
    out=u
    if active and mode!='none':
        diff=p[i]-pos
        front=abs(b)<45
        if mode=='now':front=abs((math.atan2(diff[1],diff[0])-h+math.pi)%(2*math.pi)-math.pi)<math.pi/4
        if mode=='mpc':
            # Discrete receding horizon, replan each decision. Uniform full braking.
            # Among feasible candidates minimize change in steering. If none
            # feasible maximize minimum separation, then minimize steering change.
            def score(a):
                z=rollout_risk(pos,h,s,p,v,*a,q)[0]
                return min(q.d_safe,z),-abs(a[0]-u[0])
            out=max([[w,-1.] for w in [u[0],u[0]*.5,0.]],key=score)
        elif mode=='all' or front:out=[.5*u[0],-1.]
    return out,dict(triggered=active,r=r,beta_deg=b,branch=mode,brake_cmd=int(out is not u),
        altered_brake=int(out[1]<u[1]-1e-6),applied=int(max(abs(a-b) for a,b in zip(u,out))>1e-6),
        pre_tau=u[1],post_tau=out[1],steer_change=abs(out[0]-u[0]))
def job(arg):
    from rass import policies as pol
    from rass.env_utils import make_env
    folder,m,map_,den,seed,rules=arg
    pol.rass_step=action
    if m=='ppo':pol.set_bc_model(PPO())
    if m=='bc':
        from rass.bc import BCModel
        assert sha(st.MODEL)==st.MODEL_SHA
        pol.set_bc_model(BCModel.load(str(st.MODEL)))
    rows=[]
    for rule in rules:
        j=(m,map_,den,rule)
        f=st.cached(folder,j,seed)
        if not f.exists():
            mode,a,d=st.RULES[rule]
            pol.configure(st.make_method(rule,m,mode,d_safe=d,steer_atten=a))
            env=make_env(map_,den,pol.POLICY_CLASSES[m],num_scenarios=1,start_seed=seed)
            try:
                pol.set_env_ref(env)
                row=st.episode(env,pol,seed,j)
            finally:env.close()
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(f)
        rows.append(st.readrow(folder,j,seed))
    return rows
def stage(name,seeds,config,smoke=False):
    folder=R/name
    (folder/'raw').mkdir(parents=True,exist_ok=True)
    tasks=[(folder,m,g,d,s,rules[i:i+4]) for s in seeds for g,d in ([('X',.3)] if smoke else cells) for m,rules in config.items() for i in range(0,len(rules),4)]
    rows=[]
    with st.mp.get_context('spawn').Pool(18,maxtasksperchild=14) as pool:
        for a in pool.imap_unordered(job,tasks):
            rows.extend(a)
            if len(rows)%40<4:print('PROGRESS',name,len(rows),flush=True)
    rows.sort(key=lambda z:tuple(z[k] for k in ['planner','map','density','seed','rule']))
    assert len(rows)==sum(len(x[-1]) for x in tasks)
    st.export(rows,R/(name+'.csv'))
    print('DONE',name,len(rows),flush=True)
    return rows
def choose(rows):
    sel={};summary=[]
    for m in models:
        sel[m]={}
        for a in arms:
            candidates=[]
            for d in grid:
                r=a+str(d)
                z=[x for x in rows if x['planner']==m and x['rule']==r]
                assert len(z)==90
                total=lambda k:sum(x[k] for x in z)
                b=100*total('brake_steps')/total('steps')
                loss=(total('crash_vehicle'),total('crash_or_oor'),-total('arrive_dest'),b,d)
                candidates.append((loss,r))
                summary.append([m,r,*loss])
            sel[m][a]=dict(best=min(candidates)[1],budget=min(candidates,key=lambda t:(max(0,t[0][3]-1),t[0]))[1])
    return sel,summary
def main():
    R.mkdir(exist_ok=True,parents=True)
    def freeze(f,x):
        p=R/f
        if p.exists():assert json.loads(p.read_text())==x
        else:p.write_text(json.dumps(x,indent=2))
    freeze('protocol.json',dict(code=sha(st.ROOT/'fair.py'),parent=st.digest(),ppo=sha(actor),tune=[360,369],test=[400,429],budget_pct=1,primary='tuned now minus tuned front, crash_vehicle, Holm over 3 planners, other comparisons exploratory'))
    stage('pilot',[901],{m:['base']+[a+'35' for a in arms] for m in models},True)
    rows=stage('tune',range(360,370),{m:[a+str(d) for a in arms for d in grid] for m in models})
    sel,summary=choose(rows)
    freeze('selected.json',sel)
    test={m:sorted(set(['base']+[a+'35' for a in arms]+[r for k in s.values() for r in k.values()])) for m,s in sel.items()}
    stage('test',range(400,430),test)
    with zipfile.ZipFile(st.ROOT/'fair_results.zip','w',zipfile.ZIP_DEFLATED) as zipf:
        for f in [*R.glob('*.csv'),*R.glob('*.json'),st.ROOT/'fair.py']:zipf.write(f,f.name)
    print('ARCHIVED',sha(st.ROOT/'fair_results.zip'),flush=True)
if __name__=='__main__':main()

