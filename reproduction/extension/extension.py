"""Grid expansion and delayed state sensitivity. Run beside fair.py."""
import fair as f
import study as st
import json,zipfile,csv
R=st.ROOT/'runs/extension'
old=f.R
f.R=R
extra=[55,60,65]
f.grid=f.grid+extra
for a in f.arms:
    for d in f.grid:
        st.RULES[a+str(d)]=(a,.5,d/10)
        st.RULES['lag'+a+str(d)]=('lag'+a,.5,d/10)
orig=f.action
episode=st.episode
last=None
def reset(*args):
    global last
    last=None
    return episode(*args)
def delay(pos,h,s,p,v,u,q,mode):
    global last
    if not mode.startswith('lag'):return orig(pos,h,s,p,v,u,q,mode)
    current=(pos.copy(),h,s,p.copy(),v.copy())
    context=current if last is None else last
    last=current
    return orig(*context,u,q,mode[3:])
f.action=delay
st.episode=reset
def save(k,x):
    p=R/k
    if p.exists():assert json.loads(p.read_text())==x
    else:p.write_text(json.dumps(x,indent=2))
def main():
    R.mkdir(exist_ok=True,parents=True)
    save('lock.json',dict(study=st.digest(),fair=f.sha(st.ROOT/'fair.py'),code=f.sha(st.ROOT/'extension.py'),original=f.sha(old/'tune.csv'),extra=extra,calibration=[360,369],test=[450,479],primary='expanded collision-first Now minus Front V, Holm over 3 models. Other effects exploratory. Supervisor observes previous frame, first frame current. Planner and actuator unmodified.'))
    f.stage('smoke',[902],{m:['lag'+a+'55' for a in f.arms] for m in f.models},True)
    rows=f.stage('extra',range(360,370),{m:[a+str(d) for a in f.arms for d in extra] for m in f.models})
    with (old/'tune.csv').open() as fp:
        for x in csv.DictReader(fp):
            for k in ['crash_vehicle','crash_or_oor','arrive_dest','brake_steps','steps']:x[k]=int(x[k])
            rows.append(x)
    sel,_=f.choose(rows)
    save('expanded.json',sel)
    prev=json.loads((old/'selected.json').read_text())
    config={}
    for m in f.models:
        a=[v['best'] for v in sel[m].values()]
        config[m]=sorted(set(a+['lag'+k for k in a]+[v['best'] for v in prev[m].values()]))
    f.stage('held',range(450,480),config)
    z=st.ROOT/'extension.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as b:
        for t in [*R.glob('*.csv'),*R.glob('*.json'),st.ROOT/'extension.py']:b.write(t,t.name)
    print('ARCHIVED',f.sha(z))
if __name__=='__main__':main()
