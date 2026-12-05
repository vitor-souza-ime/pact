"""Paired summaries and seed-cluster descriptive bootstrap for completed MetaDrive batches."""
import argparse,csv
from pathlib import Path
import numpy as np
from pilot import write_csv

def analyze(out):
    with (out/'episodes.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    if any(r['protocol_status']=='invalid' for r in rows):raise ValueError('Invalid episode: fix protocol before analysis')
    keys={(r['scenario'],r['seed']) for r in rows};methods=sorted({r['method'] for r in rows});idx={(r['method'],r['scenario'],r['seed']):r for r in rows}
    if len(idx)!=len(rows) or len(idx)!=len(keys)*len(methods):raise ValueError('Unpaired or duplicate episodes')
    metrics=('collision','departure','moving_infeasible_steps','min_route_gap_m','curve_distance_m','geometry_exposed','inconsistent_steps','progress_m','jerk_rms','moving_jerk_rms','progress_15s_m','time_moving_s','hard_infeasible_steps','moving_hard_infeasible_steps','p95_decision_us','stop_during_fault_s')
    summaries=[]
    for sc in sorted({k[0] for k in keys}):
        for m in methods:
            g=[r for r in rows if r['method']==m and r['scenario']==sc]
            summaries.append(dict(scenario=sc,method=m,n=len(g),full_fault_windows=sum(int(r['complete_fault_windows']) for r in g),**{f'mean_{metric}':np.mean([float(r[metric]) for r in g]) for metric in metrics}))
    write_csv(out/'by_scenario.csv',summaries)
    if 'pact' not in methods:return
    seeds=sorted({k[1] for k in keys});rng=np.random.default_rng(12345);boot=rng.integers(0,len(seeds),size=(10000,len(seeds)));result=[]
    for m in methods:
        if m=='pact':continue
        for metric in metrics:
            # Retain adverse early terminations; time/progress/jerk can be censored.
            ds=np.array([np.mean([float(idx['pact',sc,s][metric])-float(idx[m,sc,s][metric]) for sc,ss in keys if ss==s]) for s in seeds]);ci=np.percentile(ds[boot].mean(axis=1),[2.5,97.5])
            result.append(dict(reference=m,metric=metric,paired_difference=ds.mean(),bootstrap95_lo=ci[0],bootstrap95_hi=ci[1],seed_clusters=len(seeds)))
    write_csv(out/'paired_bootstrap.csv',result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();analyze(Path(a.out))
