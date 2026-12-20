"""Rebuild all numeric table bodies in main.tex.
Run from the experiments folder after check.py and historical.py.
Use --verify manuscript-directory to check a source distribution.
"""
from pathlib import Path
import sys
import pandas as pd
P=Path(__file__).resolve().parent
R=P/'results'
D=P.parent/'data'
def get(name):return pd.read_csv(R/(name+'.csv'))
def save(folder,label,rows,verify):
    path=folder/(label+'.tex')
    body='\n'.join(rows)+'\n'
    if verify:assert path.read_text(encoding='utf-8-sig')==body,path.name
    else:path.write_text(body,encoding='utf8')
def each(values):return '&'.join(map(str,values))+r'\\'
def b(val):return f'{val:.2f}'
names={'base':'Base','front05':r'\fg{}','front10':r'\fg{}','all05':r'\aall{}','all10':r'\aall{}','now05':r'\nowgate{}','ttc':'TTC','rass':'RASS','cpa':'CPA'}
plan={'idm':'IDM','bc':'BC-200'}
def build(folder,verify):
    if not verify:folder.mkdir(parents=True,exist_ok=True)
    t=get('archive_counts')
    rows=[]
    for m in ['IDM','CT','BC-20','BC-200','PPO']:
        x=t[t.planner==m].set_index('rule').loc[['Base','All','RASS']]
        assert (x.n==270).all()
        rows.append(each([m,*x.any_crash,*x.vehicle]))
    save(folder,'archive',rows,verify)
    t=get('core_results')
    rows=[]
    for m,s in plan.items():
        if rows:rows.append(r'\midrule')
        for k in ['base','ttc','cpa','rass','front05','all05','front10','all10']:
            h=t[(t.planner==m)&(t.rule==k)].iloc[0]
            assert h.n==270
            rows.append(each([s if k=='base' else '',names[k],'--' if k=='base' else ('1' if k.endswith('10') else '0.5'),
                h.crash_vehicle,h.crash_or_oor,h.arrive_dest,h.max_step,b(h.brake_pct)]))
    save(folder,'controlled',rows,verify)
    t=pd.read_csv(D/'core'/'paired.csv').dropna(subset=['holm_primary'])
    def line(s,a,estimate,lo,hi,p):
        return each([s,a,'$'+b(estimate)+'$',f'$[{b(lo)},{b(hi)}]$',f'{p:.4f}' if p>=.0001 else '$<0.0001$'])
    rows=[r'\multicolumn{5}{@{}l}{\aall{} minus \fg{}, seeds 300--329}\\']
    for m,s in plan.items():
        for a,k in [('0.5','all05'),('1','all10')]:
            h=t[(t.planner==m)&(t.A==k)].iloc[0]
            rows.append(line(s,a,h.delta_pp,h.lo_pp,h.hi_pp,h.holm_primary))
    if not (D/'validation'/'tests.csv').exists():return
    rows+= [r'\midrule',r'\multicolumn{5}{@{}l}{\nowgate{} minus \fg{}, seeds 330--359}\\']
    t=pd.read_csv(D/'validation'/'tests.csv')
    for m,s in plan.items():
        h=t[t.planner==m].iloc[0]
        rows.append(line(s,'0.5',h.delta_pp,h.lo,h.hi,h.holm))
    save(folder,'paired_tests',rows,verify)
    t=get('validation_results')
    rows=[]
    for m,s in plan.items():
        if rows:rows.append(r'\midrule')
        for k in ['front05','now05','all05']:
            h=t[(t.planner==m)&(t.rule==k)].iloc[0]
            assert h.n==270
            rows.append(each([s if k=='front05' else '',names[k],h.crash_vehicle,h.crash_or_oor,h.out_of_road,h.arrive_dest,h.max_step,b(h.brake_pct)]))
    save(folder,'followup',rows,verify)
if __name__=='__main__':
    verify='--verify' in sys.argv
    folder=Path(sys.argv[-1]) if verify else P.parent/'paper'
    build(folder,verify)

