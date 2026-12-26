"""Rebuild the logged fresh scenarios, matching vehicle identities within a single run only.
Run in a separate process with PYTHONHASHSEED=0. No training or parameter search.
"""
from pathlib import Path
import os,sys,json,hashlib,csv,time,math,collections,platform,argparse,traceback
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'reproduction/data/fresh/episodes.csv'
SERVER=HERE.parent/'reproduction/server'
sys.path.insert(0,str(SERVER))
def key(row):return tuple(row[k] for k in ('planner','seed','map','density'))
def fork(alerts):
    for i,a in enumerate(alerts):
        if (a[4]=='F')!=(a[5]=='F'):return i,a[4]+a[5]
    return None,'same'
def prepare():
    data=collections.defaultdict(dict)
    with DATA.open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if r['rule'] not in ('now05','front05'):continue
            data[key(r)][r['rule']]=r
    assert len(data)==540
    todo=[]; counts=collections.Counter()
    for pair in data.values():
        f,n=pair['front05'],pair['now05']
        x,y=map(lambda r:json.loads(r['alert_log']),(f,n))
        j,group=fork(x)
        assert fork(y)==(j,group)
        assert x==y if j is None else x[:j+1]==y[:j+1]
        counts[group]+=1

        for row,other in ((f,n),(n,f)):

            todo.append(dict(old=row,other=int(other['crash_vehicle']),group=group,j=j))
    todo.sort(key=lambda t:(int(t['old']['crash_vehicle'])==0,t['group']!='FL',t['other'],t['old']['rule'],int(t['old']['steps'])))
    assert counts['FL']==164 and sum(t['group']=='FL' and t['other']==0 and t['old']['crash_vehicle']=='1' and t['old']['rule']=='front05' for t in todo)==45
    return todo
def create_hook():
    import numpy as np
    import validate_gate,bearing,study as st
    from rass import policies as pol
    from metadrive.engine.core import engine_core as ec
    from metadrive.constants import MetaDriveType as MT
    from metadrive.utils.utils import get_object_from_node
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    from metadrive.version import asset_version,VERSION
    assert asset_version()==VERSION=='0.4.3'
    base_sur=pol._surrounding_agents
    base_inst=st.instrument
    base_cb=ec.collision_callback
    base_check=BaseVehicle._state_check
    loc={}
    def surround(ego):
        op,ov=base_sur(ego)
        loc['ego']=ego
        loc['n']+=1
        return op,ov
    def act(pos,head,speed,op,ov,action,params,mode):
        if loc['first'] is None:
            for values in (pos,[head,speed],op,ov,action):
                array=np.asarray(values,dtype='<f8').reshape(-1)
                loc['digest'].update(str(array.size).encode()+b':'+array.tobytes())
        out,info=base_inst(pos,head,speed,op,ov,action,params,mode)
        if info['triggered'] and loc['first'] is None:
            a=bearing.log[-1]
            if (a[4]=='F')!=(a[5]=='F'):
                ego=loc['ego']
                objs=[obj for oid,obj in pol.get_engine().get_objects().items()
                      if obj is not ego and oid!=ego.id and isinstance(obj,BaseVehicle)
                      and np.asarray(obj.position).size>=2 and np.asarray(obj.velocity).size>=2]
                assert np.array_equal(op,np.array([np.asarray(v.position).reshape(-1)[:2] for v in objs]))
                assert np.array_equal(ov,np.array([np.asarray(v.velocity).reshape(-1)[:2] for v in objs]))
                risk,b,i,k=bearing.rollout_risk(pos,head,speed,op,ov,*bearing.clip_action(action),params)
                assert i>=0 and risk==a[1] and k==a[0]
                obj=objs[i]
                loc['first']=(loc['n']-1,len(bearing.log)-1,obj,str(obj.id))
                loc['target_index']=int(i)
        return out,info
    def contact(c,source):
        if loc.get('ego') is None:return
        a,b=c.getNode0(),c.getNode1()
        if a.getName()!=MT.VEHICLE or b.getName()!=MT.VEHICLE:return
        try:
            u,v=get_object_from_node(a),get_object_from_node(b)
            if u is loc['ego'] or v is loc['ego']:
                other=v if u is loc['ego'] else u
                assert other is not None and other is not loc['ego']
                loc['contacts'].append((loc['n'],str(other.id),other,source))
        except Exception as exc:loc['errors'].append(str(exc))
    def cb(c):
        base_cb(c)
        contact(c,'callback')
    def check(self):
        x=base_check(self)
        if self is loc.get('ego') and self.crash_vehicle:
            for world in (self.engine.physics_world.static_world,self.engine.physics_world.dynamic_world):
                for c in world.contactTest(self.chassis.node(),True).getContacts():contact(c,'state')
        return x
    pol._surrounding_agents=surround
    ec.collision_callback=cb
    BaseVehicle._state_check=check
    st.instrument=act
    return st,loc

def trial(t,st,loc,root):
    before=time.perf_counter()
    o=t['old']
    loc.clear();loc.update(digest=hashlib.sha256(),n=0,first=None,contacts=[],errors=[],ego=None)
    job=(o['planner'],o['map'],float(o['density']),o['rule'])
    seed=int(o['seed'])
    f=st.cached(root,job,seed)
    if f.exists(): # retry after interruption, preserve the old record
        f.rename(f.with_suffix('.interrupted'+str(time.time_ns())))
    st.worker((root,job,[seed]))
    r=json.loads(f.read_text())
    assert r['steps']==loc['n']
    a,b=json.loads(o['alert_log']),json.loads(r['alert_log'])
    simple=['block_ids','steps','trigger_steps','brake_steps','changed_steps',*st.FLAGS]
    conflicts=[k for k in simple if str(r[k])!=o[k]]
    float_fields=['distance_m','completion','first_crash_s','first_trigger_s']
    for k in float_fields:
        if r[k] is None and not o[k]:continue
        if r[k] is None or not o[k] or abs(r[k]-float(o[k]))>1.e-6:conflicts.append(k)
    def eq(x,y):
        return all(u==v if isinstance(u,str) else abs(u-v)<1e-6 for u,v in zip(x,y,strict=True))
    prefix=len(a) if t['j'] is None else t['j']+1
    prefix_ok=len(b)>=prefix and all(eq(x,y) for x,y in zip(a[:prefix],b[:prefix]))
    if len(a)!=len(b) or not all(eq(x,y) for x,y in zip(a,b)):conflicts.append('alerts')
    result={k:o[k] for k in ('planner','seed','map','density','rule')}
    result.update(original_vehicle=int(o['crash_vehicle']),original_group=t['group'],original_other_crash=t['other'],original_alert=prefix,
                  original_steps=int(o['steps']),prefix_ok=prefix_ok,replay_steps=r['steps'],
                  replay_group=fork(b)[1],replay_vehicle=r['crash_vehicle'],
                  conflicts=';'.join(conflicts),reproduced=not conflicts and prefix_ok,
                  replay_target='',contact_ids='',delay_s='',match='unresolved',sources='',
                  errors=';'.join(loc['errors']),duration=round(time.perf_counter()-before,3))
    result.update(prefix_hash=loc['digest'].hexdigest(),target_index=loc.get('target_index'),contacts=len(loc['contacts']))
    if loc['first'] is not None:
        i,j,obj,oid=loc['first']
        result.update(replay_target=oid,replay_alert=j+1,decision_s=i/10)
        if loc['contacts'] and r['crash_vehicle']:
            step=min(z[0] for z in loc['contacts'])
            hits=[(id_,v) for m,id_,v,_ in loc['contacts'] if m==step]
            ids={id_ for id_,v in hits}
            result.update(contact_ids=';'.join(sorted(ids)),delay_s=(step-i)/10,
                          sources=';'.join(sorted(set(z[3] for z in loc['contacts']))))
            if step==r['steps'] and step>i and not loc['errors'] and len(ids)==1:
                if all(v is obj and id_==oid for id_,v in hits):result['match']='same'
                if all(v is not obj and id_!=oid for id_,v in hits):result['match']='different'
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='test')
    parser.add_argument('--select',default='all')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    todo=prepare()
    print('Tasks',len(todo),collections.Counter((t['group'],t['other'],t['old']['rule']) for t in todo),flush=True)
    if args.select=='plan':return
    if args.select!='all':todo=[todo[int(i)] for i in args.select.split(',')]
    root=HERE/args.out
    (root/'raw').mkdir(parents=True,exist_ok=True)
    st,loc=create_hook()
    done=set()
    if (root/'audit.jsonl').exists():
        for ln in (root/'audit.jsonl').read_text().splitlines():
            rr=json.loads(ln)
            done.add(key(rr)+(rr['rule'],))
    for t in todo[:args.limit]:
        if key(t['old'])+(t['old']['rule'],) in done:continue
        x=trial(t,st,loc,root)
        print(json.dumps(x),flush=True)
        with (root/'audit.jsonl').open('a') as f:f.write(json.dumps(x)+'\n')
if __name__=='__main__':main()

