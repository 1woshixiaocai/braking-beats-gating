from pathlib import Path
import pandas as pd,json,numpy as np
p=Path(__file__).resolve().parent
def extract():
 rows=[]
 for f in sorted(p.glob('fullrun*/audit.jsonl')):
  for line in f.read_text().splitlines():
   if not line.endswith('}'):continue
   a=json.loads(line)
   fname='_'.join(a[k] for k in ['planner','map','density','rule','seed'])+'.json'
   r=json.loads((f.parent/'raw'/fname).read_text())
   for k in ['crash_vehicle','steps','arrive_dest','crash_or_oor','max_step','brake_steps','first_crash_s']:
    a[k]=r[k]
   assert r['crash_vehicle']==a['replay_vehicle'] and r['steps']==a['replay_steps']
   log=json.loads(r['alert_log'])
   idx=next((j for j,b in enumerate(log) if (b[4]=='F')!=(b[5]=='F')),None)
   if idx is not None:
    assert idx+1==a['replay_alert'] and a['replay_target']
   else:assert a['replay_group']=='same'
   if a['match']!='unresolved':
    assert (a['replay_target']==a['contact_ids'])==(a['match']=='same')
    assert abs(a['decision_s']+a['delay_s']-a['steps']/10)<1e-6 and a['delay_s']>0
    assert a['contacts'] and a['crash_vehicle'] and not a['errors']
   rows.append(a)
 return pd.DataFrame(rows)
def run(complete=True):
 x=extract()
 k=['planner','seed','map','density']
 assert not x.duplicated(k+['rule']).any()
 if complete:assert len(x)==1080
 z=x[x.rule=='front05'].merge(x[x.rule=='now05'],on=k,suffixes=['_F','_N'],validate='one_to_one')
 z['prefix_ok_pair']=(z.prefix_hash_F==z.prefix_hash_N)&(z.replay_group_F==z.replay_group_N)
 print('runs/pairs/identical prefixes',len(x),len(z),sum(z.prefix_ok_pair))
 if complete:
  assert len(z)==540 and len(x.groupby(k+['rule']))==1080
  z.to_csv(p/'pairs.csv',index=False)
  x.to_csv(p/'runs.csv',index=False)
 print('original vs local, episodes',sum(x.original_vehicle!=x.replay_vehicle),'collision change;',sum(x.reproduced),'strict agreement')
 t=z[z.prefix_ok_pair & (z.replay_group_F=='FL')].copy()
 print('FL pairs',len(t))
 for side,other in [('F','N'),('N','F')]:
  a=t[(t['crash_vehicle_'+side]==1)&(t['crash_vehicle_'+other]==0)]
  print('only',side,len(a),a.groupby(['planner','match_'+side]).size().to_dict())
  same=a[a['match_'+side]=='same']
  if len(same):print('same target median, range', np.median(same['delay_s_'+side]),min(same['delay_s_'+side]),max(same['delay_s_'+side]))
  orig=z[(z.original_group_F=='FL')&(z['original_vehicle_'+side]==1)&(z['original_vehicle_'+other]==0)]
  print('original group size, retained in replication',len(orig),len(orig.merge(a[k],on=k)))
 print('all by group',z.groupby(['replay_group_F','crash_vehicle_F','crash_vehicle_N']).size().to_dict())
 if complete:
  print(x.groupby(['planner','rule'])[['crash_vehicle','brake_steps','arrive_dest','max_step']].sum())
  print('conflicts',x[x.crash_vehicle.eq(1)&x.replay_group.ne('same')&x.match.eq('unresolved')][k+['contact_ids','errors','rule']].to_string(index=False))
if __name__=='__main__':run()
