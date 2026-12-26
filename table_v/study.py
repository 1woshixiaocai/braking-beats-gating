"""Paired intervention study. No training. Run via bash launch.sh."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys, csv, json, itertools, hashlib, time, multiprocessing as mp
from pathlib import Path
import numpy as np
from rass.supervisor import rass_step, clip_action
from rass.config import make_method
from paired import pflip,holm
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'models/bc_large.pkl'
MODEL_SHA='615655c8a1c94e88c094e5e4822686c40f3e37a81446c688eb601f3960bb1897'
# mode, steering coefficient, detection threshold in m
RULES={
 'base':('none',.5,3.5), 'all05':('brake_only',.5,3.5),
 'all10':('brake_only',1.,3.5), 'front05':('gate_pass',.5,3.5),
 'front10':('gate_pass',1.,3.5), 'rass':('rass',.5,3.5),
 'cpa':('cpa',.5,3.5),'ttc':('aeb',.5,3.5)}
CORE=tuple(RULES)
for d in (2.,2.5,3.,4.,4.5,5.):
    for prefix,mode in [('all','brake_only'),('front','gate_pass')]:
        RULES[prefix+'_m'+str(int(10*d))]=(mode,.5,d)
FLAGS=('crash','crash_vehicle','crash_sidewalk','crash_building','crash_object','crash_human','out_of_road','arrive_dest','max_step')
def design(stage):
    maps=['SSS','X','C'];seeds=range(300,330);ds=[.1,.3,.5];rules=CORE
    if stage=='smoke': maps=['X'];seeds=[900];ds=[.3]
    elif stage=='junction': maps=['STS'];rules=CORE
    elif stage=='burden': rules=('all05','front05')+tuple(k for k in RULES if '_m' in k)
    elif stage!='core':raise ValueError(stage)
    return list(itertools.product(('idm','bc'),maps,ds,rules)),list(seeds)
def cpa(pos,heading,speed,op,ov,h):
    """Continuous closest approach under constant 2-D velocities on [0,h]."""
    r=np.asarray(op).reshape(-1,2)-np.asarray(pos)[:2]
    if not len(r):return float('inf')
    v=np.asarray(ov).reshape(-1,2)-speed*np.array([np.cos(heading),np.sin(heading)])
    t=np.clip(-(v*r).sum(1)/np.maximum((v*v).sum(1),1e-12),0,h)
    return float(np.linalg.norm(r+t[:,None]*v,axis=1).min())
def instrument(pos,heading,speed,op,ov,action,params,mode):
    base=clip_action(action)
    if mode=='cpa':
        r=cpa(pos,heading,speed,op,ov,params.horizon)
        active=r<params.d_safe
        out=[params.steer_atten*base[0],-1.] if active else base
        info=dict(branch='cpa' if active else 'none',triggered=active,r=r,beta_deg=None)
    else:
        out,info=rass_step(pos,heading,speed,op,ov,action,params,mode)
    info.update(brake_cmd=int(info['branch'] in ('longitudinal','aeb','cpa')),
                applied=int(max(abs(x-y) for x,y in zip(base,out))>1e-6),
                altered_brake=int(out[1]<base[1]-1e-6 and out[1]<=-.999999),
                steer_change=abs(out[0]-base[0]),pre_tau=base[1],post_tau=out[1])
    return out,info
def region(env):
    """Union of overlaps of perpendicular straight-lane strips within X.
    X is axis-aligned in the single-block map. Reject unexpected geometry.
    """
    from metadrive.component.lane.straight_lane import StraightLane
    block,=[b for b in env.current_map.blocks if b.ID=='X']
    strips=[[],[]]
    for edges in block.block_network.graph.values():
        for lanes in edges.values():
            for lane in lanes:
                if not isinstance(lane,StraightLane):continue
                a,b=np.array(lane.start)[:2],np.array(lane.end)[:2]
                k=int(np.argmax(abs(b-a)))
                if abs(b[1-k]-a[1-k])>1.e-4:continue
                pad=np.zeros(2);pad[1-k]=lane.width_at(0.)/2
                strips[k].append((np.minimum(a,b)-pad,np.maximum(a,b)+pad))
    boxes=[]
    for (l,h),(v,w) in itertools.product(*strips):
        lo=np.maximum(l,v);hi=np.minimum(h,w)
        if np.all(hi-lo>1.e-5):boxes.append([*lo,*hi])
    if not boxes:raise RuntimeError('No orthogonal X lane overlap. Inspect map geometry.')
    return np.array(boxes)
def inside(zone,xy):
    x,y=xy[:2]
    return bool(((zone[:,0]<=x)&(zone[:,1]<=y)&(zone[:,2]>=x)&(zone[:,3]>=y)).any())
def episode(env,pol,seed,job):
    from rass.env_utils import _vehicle_objects
    base,road,density,rule=job
    env.reset(seed=seed)
    if int(env.current_seed)!=seed:raise RuntimeError('unexpected scenario seed')
    dt=env.config['physics_world_step_size']*env.config['decision_repeat']
    assert abs(dt-.1)<1e-7
    block_ids=''.join(str(b.ID) for b in env.current_map.blocks)
    if not block_ids.endswith(road):raise RuntimeError(('unexpected map',road,block_ids))
    zone=region(env) if road=='X' else None
    row=dict(planner=base,map=road,density=density,rule=rule,seed=seed,
             block_ids=block_ids,threshold=RULES[rule][2],steering=RULES[rule][1],
             trigger_steps=0,brake_steps=0,changed_steps=0,added_brake_steps=0,brake_onsets=0,
             steer_change_sum=0.,distance_m=0.,first_trigger_s=None,first_brake_s=None,
             first_changed_s=None,first_trigger_inside=None,first_trigger_beta=None,
             first_trigger_tau=None,first_trigger_output_tau=None,
             entry_s=None,exit_s=None,zone_samples=0,overlap_samples=0,other_samples=0,
             zone_boxes=0 if zone is None else len(zone),first_crash_s=None)
    row.update({k:0 for k in FLAGS})
    prev=False
    # Sample centres at t=0 and after each action. Keep all in-zone events,
    # including other vehicles that entered before ego.
    events=[];present=set();track={}
    def snapshot(t):
        nonlocal present
        if zone is None:return False
        ego=env.agent
        here=inside(zone,ego.position)
        now={'E'} if here else set()
        for o in _vehicle_objects(ego,env):
            if inside(zone,o.position):
                if o.id not in track:track[o.id]='V'+str(len(track))
                now.add(track[o.id])
        for key in sorted(present-now):events.append([t,key,'out'])
        for key in sorted(now-present):events.append([t,key,'in'])
        if here and row['entry_s'] is None:row['entry_s']=t
        if not here and 'E' in present and row['exit_s'] is None:row['exit_s']=t
        present=now
        return here
    here=snapshot(0.)
    for i in range(600):
        t=i/10
        other=bool(present-{'E'})
        row['zone_samples']+=int(here);row['overlap_samples']+=int(here and other)
        row['other_samples']+=int(other)
        pos=np.array(env.agent.position)[:2].copy()
        pol.STEP_INFO.pop('brake_cmd',None)
        _,_,done,truncated,inf=env.step(np.zeros(2,dtype=np.float32))
        si=pol.get_step_info()
        brake=si['brake_cmd']
        row['distance_m']+=float(np.linalg.norm(np.array(env.agent.position)[:2]-pos))
        row['trigger_steps']+=int(si['triggered'])
        row['brake_steps']+=brake
        row['brake_onsets']+=int(brake and not prev);prev=brake
        row['added_brake_steps']+=si['altered_brake']
        row['changed_steps']+=si['applied']
        row['steer_change_sum']+=si['steer_change']
        if si['triggered'] and row['first_trigger_s'] is None:
            row.update(first_trigger_s=t,first_trigger_inside=int(here) if zone is not None else None,
                       first_trigger_beta=si['beta_deg'] if RULES[rule][0] not in ('aeb','cpa') else None,
                       first_trigger_tau=si['pre_tau'],first_trigger_output_tau=si['post_tau'])
        if brake and row['first_brake_s'] is None:row['first_brake_s']=t
        if si['applied'] and row['first_changed_s'] is None:row['first_changed_s']=t
        for k in FLAGS:row[k]|=int(bool(inf[k]))
        if inf['crash'] and row['first_crash_s'] is None:row['first_crash_s']=(i+1)/10
        here=snapshot((i+1)/10)
        if done or truncated:break
    row.update(steps=i+1,elapsed_s=(i+1)/10,terminated=int(done),truncated=int(truncated),
               completion=float(inf['route_completion']),crash_or_oor=int(row['crash'] or row['out_of_road']),
               cap_reached=int(i+1==600),zone_events=json.dumps(events,separators=(',',':')),
               zone_bounds=json.dumps(zone.round(5).tolist()) if zone is not None else None)
    if zone is not None:
        row['entry_status']='entered' if row['entry_s'] is not None else '+'.join(k for k in ('crash','out_of_road','arrive_dest','max_step','cap_reached','truncated') if row[k]) or 'other_end'
    else:row['entry_status']='outside_protocol'
    assert row['crash']==max(row[k] for k in FLAGS[1:6])
    return row

def digest():
    h=hashlib.sha256()
    for f in [ROOT/'study.py', ROOT/'paired.py',*sorted((ROOT/'rass').glob('*.py'))]:
        h.update(f.read_bytes())
    return h.hexdigest()
def cached(folder,j,s):
    return folder/'raw'/('_'.join(map(str,(*j,s)))+'.json')
def readrow(folder,j,s):
    r=json.loads(cached(folder,j,s).read_text())
    assert tuple(r[k] for k in ['planner','map','density','rule','seed'])==(*j,s)
    assert 1<=r['steps']<=600 and np.isfinite(r['completion'])
    assert all(r[k] in [0,1] for k in FLAGS)
    return r
def worker(arg):
    folder,j,seeds=arg
    missing=[]
    for s in seeds:
        if cached(folder,j,s).exists():readrow(folder,j,s)
        else:missing.append(s)
    if not missing:return
    from rass import policies as pol
    from rass.env_utils import make_env
    base,road,density,rule=j
    mode,steer,d=RULES[rule]
    pol.rass_step=instrument
    pol.configure(make_method(rule,base,mode,steer_atten=steer,d_safe=d))
    if base=='bc':
        from rass.bc import BCModel
        if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=MODEL_SHA:raise ValueError('BC weight mismatch')
        pol.set_bc_model(BCModel.load(str(MODEL)))
    env=make_env(road,density,pol.POLICY_CLASSES[base],num_scenarios=len(seeds),start_seed=seeds[0])
    try:
        pol.set_env_ref(env)
        for s in missing:
            row=episode(env,pol,s,j)
            f=cached(folder,j,s)
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(f)
    finally:env.close()
def export(rows,path):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)
def analyse(stage,folder):
    jobs,seeds=design(stage)
    rows=[readrow(folder,j,s) for j in jobs for s in seeds]
    assert len(rows)==len(jobs)*len(seeds)
    export(rows,folder/'episodes.csv')
    summary=[];pairs=[];timings=[];interaction=[]
    rules=list(dict.fromkeys(j[3] for j in jobs))
    for base in ('idm','bc'):
        groups={k:sorted([r for r in rows if r['planner']==base and r['rule']==k],key=lambda r:(r['seed'],r['map'],r['density'])) for k in rules}
        def vals(rule,k):return np.array([r[k] for r in groups[rule]],float)
        for k,g in groups.items():
            total=vals(k,'steps').sum()
            mean=lambda name:vals(k,name).mean()
            summary.append(dict(planner=base,rule=k,n=len(g),**{z:mean(z) for z in (*FLAGS,'crash_or_oor','completion','elapsed_s')},
                brake_share=vals(k,'brake_steps').sum()/total,added_brake_share=vals(k,'added_brake_steps').sum()/total,
                action_changed_share=vals(k,'changed_steps').sum()/total,
                onsets_per_km=1000*vals(k,'brake_onsets').sum()/max(1e-10,vals(k,'distance_m').sum())))
        if stage=='smoke':continue
        draws=np.random.default_rng(2027).integers(0,len(seeds),(20000,len(seeds)))
        def contrast(diff):
            d=diff.reshape(len(seeds),-1).sum(1).astype(int)
            x=d*len(d)/len(diff)*100
            lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5])
            return dict(delta_pp=x.mean(),lo_pp=lo,hi_pp=hi,p=pflip(d))
        if stage!='burden':
            for a,b in [('all05','front05'),('all10','front10'),('all05','all10'),('front05','front10'),('all05','rass'),('all05','cpa'),('all05','ttc'),('all05','base'),('front05','rass')]:
                for metric in ('crash_vehicle','crash','crash_or_oor','arrive_dest','out_of_road','max_step'):
                    diff=vals(a,metric)-vals(b,metric)
                    pairs.append(dict(planner=base,A=a,B=b,metric=metric,**contrast(diff),holm_primary=''))
                if stage=='core':
                    z=[(x,y) for x,y in zip(groups[a],groups[b]) if x['map']=='X']
                    both=[(x,y) for x,y in z if x['entry_s'] is not None and y['entry_s'] is not None]
                    before=lambda r:r['first_trigger_s'] is not None and r['entry_s'] is not None and r['first_trigger_s']<r['entry_s']
                    delta=[x['entry_s']-y['entry_s'] for x,y in both]
                    timings.append(dict(planner=base,A=a,B=b,n=len(z),entered_A=sum(x['entry_s'] is not None for x,y in z),
                        entered_B=sum(y['entry_s'] is not None for x,y in z),both_entered=len(both),
                        pre_entry_trigger_A=sum(before(x) for x,y in z),pre_entry_trigger_B=sum(before(y) for x,y in z),
                        mean_entry_difference_s=np.mean(delta) if delta else '',
                        median_entry_difference_s=np.median(delta) if delta else '',
                        mean_overlap_A_s=np.mean([x['overlap_samples']*.1 for x,y in z]),
                        mean_overlap_B_s=np.mean([y['overlap_samples']*.1 for x,y in z])))
            for metric in ('crash_vehicle','crash'):
                diff=(vals('all05',metric)-vals('front05',metric))-(vals('all10',metric)-vals('front10',metric))
                interaction.append(dict(planner=base,metric=metric,**contrast(diff)))
    export(summary,folder/'summary.csv')
    if pairs:
        if stage=='core':
            primary=[r for r in pairs if (r['A'],r['B']) in [('all05','front05'),('all10','front10')] and r['metric']=='crash_vehicle']
            assert len(primary)==4
            for r,h in zip(primary,holm([r['p'] for r in primary])):r['holm_primary']=h
        export(pairs,folder/'paired.csv')
        export(interaction,folder/'interaction.csv')
    if timings:export(timings,folder/'timing_X.csv')
    print('Complete',stage,len(rows),'episodes',folder,flush=True)
def main():
    from importlib.metadata import version
    stage=sys.argv[1];n=int(os.getenv('WORKERS','4'))
    assert 1<=n<=128
    jobs,seeds=design(stage)
    folder=ROOT/'runs'/stage
    (folder/'raw').mkdir(exist_ok=True,parents=True)
    meta=dict(stage=stage,code=digest(),model=MODEL_SHA,seeds=seeds,python=sys.version,
              packages={x:version(x) for x in ['metadrive-simulator','scikit-learn','numpy','panda3d','gymnasium','scipy']})
    assert meta['packages']['metadrive-simulator']=='0.4.3'
    assert meta['packages']['scikit-learn']=='1.6.1'
    path=folder/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=meta:raise ValueError('Protocol or environment changed. Use a fresh runs directory.')
    path.write_text(json.dumps(meta,indent=2))
    if '--analyse' not in sys.argv:
        args=[(folder,j,seeds) for j in jobs]
        # Initialize assets once before spawning more workers.
        if stage=='smoke':worker(args.pop(0))
        with mp.get_context('spawn').Pool(n,maxtasksperchild=3) as pool:
            for i,_ in enumerate(pool.imap_unordered(worker,args),1):print(f'{stage} {i}/{len(args)} cells',flush=True)
    analyse(stage,folder)
    (folder/'COMPLETE').write_text(digest())
if __name__=='__main__':main()

