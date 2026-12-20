"""Exploratory bearing ablation. Run with the same venv after launch.sh smoke.
Same closest target, rollout threshold 3.5 m, same braking/steering response.
Change only the time at which target bearing is read. Repeat the original
front05 arm for a deterministic outcome and measurement check. No tuning.
"""
import study as st
from rass.supervisor import rollout_risk, wrap_deg, clip_action
import numpy as np, math, os, json, itertools, hashlib, zipfile
log=[]
original_episode=st.episode
original_instrument=st.instrument
def sector(beta):
    return 'F' if abs(beta)<45 else ('L' if abs(beta)<135 else 'R')
def capture(pos,heading,speed,op,ov,action,params,mode):
    u=clip_action(action)
    out,info=original_instrument(pos,heading,speed,op,ov,u,params,'gate_pass')
    if not info['triggered']:return out,info
    r,b,i,k=rollout_risk(pos,heading,speed,op,ov,*u,params)
    assert i>=0 and abs(r-info['r'])<1.e-9 and abs(b-info['beta_deg'])<1.e-9
    dp=np.asarray(op)[i]-np.asarray(pos)
    dx,dy=dp
    now=wrap_deg(math.degrees(math.atan2(dy,dx)-heading))
    vx,vy=np.asarray(ov)[i]
    fwd=math.cos(heading)*dx+math.sin(heading)*dy
    side=math.cos(heading)*dy-math.sin(heading)*dx
    parallel=math.cos(heading)*vx+math.sin(heading)*vy
    across=math.cos(heading)*vy-math.sin(heading)*vx
    log.append([k,r,now,b,sector(now),sector(b),fwd,side,parallel,across,float(speed)])
    if mode=='present':
        use=sector(now)=='F'
        out=[params.steer_atten*u[0],-1.] if use else u
        info.update(branch={'F':'longitudinal','L':'lateral','R':'rear'}[sector(now)],
          beta_deg=now,brake_cmd=int(use),applied=int(max(abs(x-y) for x,y in zip(u,out))>1e-6),
          altered_brake=int(out[1]<u[1]-1e-6 and out[1]<=-.999999),
          steer_change=abs(out[0]-u[0]),post_tau=out[1])
    return out,info
def episode(*args):
    log.clear()
    r=original_episode(*args)
    assert len(log)==r['trigger_steps']
    r['alert_log']=json.dumps(log,allow_nan=False,separators=(',',':'))
    return r
st.RULES['now05']=('present',.5,3.5)
st.instrument=capture
st.episode=episode
def main():
    root=st.ROOT/'runs'/'bearing'
    (root/'raw').mkdir(exist_ok=True,parents=True)
    seeds=list(range(300,330))
    jobs=list(itertools.product(('idm','bc'),('SSS','X','C'),(.1,.3,.5),('front05','now05')))
    protocol=dict(parent=st.digest(),sha256=hashlib.sha256((st.ROOT/'bearing.py').read_bytes()).hexdigest(),
                  columns=['k','min_r','now_deg','closest_deg','now_class','closest_class','forward_m','side_m','other_v_forward','other_v_side','ego_speed'])
    p=root/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    p.write_text(json.dumps(protocol,indent=2))
    with st.mp.get_context('spawn').Pool(int(os.environ.get('WORKERS','4')),maxtasksperchild=3) as pool:
        for i,_ in enumerate(pool.imap_unordered(st.worker,[(root,j,seeds) for j in jobs]),1):
            print('bearing',i,len(jobs),flush=True)
    rows=[st.readrow(root,j,s) for j in jobs for s in seeds]
    assert len(rows)==1080
    st.export(rows,root/'episodes.csv')
    with zipfile.ZipFile(st.ROOT/'return_bearing.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in [root/'episodes.csv',p,st.ROOT/'bearing.py']:
            z.write(f,f.relative_to(st.ROOT))
    (root/'COMPLETE').write_text(st.digest())
if __name__=='__main__':main()

