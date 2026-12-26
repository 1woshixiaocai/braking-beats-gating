import subprocess,sys,os,time,collections,json
from pathlib import Path
import full as replay
base=Path(__file__).resolve().parent
workers=int(sys.argv[1])
name=sys.argv[2]
N=len(replay.prepare())
tasks=list(range(N))
# Enqueue all members of discordant F->L pairs first.
assert N==1080
logs=[]
for i in range(workers):
    f=(base/(name+str(i)+'.log')).open('w')
    p=subprocess.Popen([sys.executable,'-B','full.py','--out',name+str(i),'--select',','.join(map(str,tasks[i::workers]))],stdout=f,stderr=subprocess.STDOUT)
    logs.append((p,f))
while any(p.poll()==None for p,f in logs):
    n=sum(len(f.read_text().splitlines()) for f in base.glob(name+'*/audit.jsonl'))
    print(n,'/',N,flush=True)
    time.sleep(20)
print('codes',[p.poll() for p,f in logs]);sys.exit(int(any(p.poll()!=0 for p,f in logs)))

