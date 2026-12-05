"""Aggregate frozen, paired MetaDrive batches without pooling dependent steps."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot import write_csv
from metadrive_pilot import META_METHODS, META_SCENARIOS
from run_experiments import SPEEDS

METRICS=('collision','departure','moving_infeasible_steps','moving_hard_infeasible_steps','hard_infeasible_steps','jerk_rms','moving_jerk_rms','progress_m','progress_15s_m','time_moving_s','stop_during_fault_s','min_route_gap_m','p95_decision_us','geometry_exposed','inconsistent_steps')


def load_batch(path, geometry, speed, methods, scenarios, n):
    config=json.loads((path/'config.json').read_text(encoding='utf-8'))
    with (path/'episodes.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    seeds=set(map(str,config['seeds']))
    expected={(m,s,k) for m in methods for s in scenarios for k in seeds}
    actual={(r['method'],r['scenario'],r['seed']) for r in rows}
    if len(seeds)!=n or actual!=expected or len(rows)!=len(expected):raise ValueError(f'Incomplete matrix: {path}')
    if config['map_type']!=geometry or config['vmax_mps']!=speed or not config['benchmark']:raise ValueError(f'Configuration mismatch: {path}')
    if any(r['protocol_status']=='invalid' for r in rows):raise ValueError(f'Invalid protocol: {path}')
    return [dict(geometry=geometry,**r) for r in rows]


def aggregate(out,n):
    out=Path(out);main=[];sweep=[]
    subset=('nominal','combined','repeated','closing_target')
    for g in ('straight','curve'):
        main+=load_batch(out/f'main_{g}',g,4.,META_METHODS,META_SCENARIOS,n)
        for speed in SPEEDS:
            sweep+=load_batch(out/f'sweep_{g}_{speed:g}',g,speed,('pact','cbf_smooth'),subset,n)
    sweep.extend(r for r in main if r['method'] in ('pact','cbf_smooth') and r['scenario'] in subset)
    write_csv(out/'main_episodes.csv',main);write_csv(out/'speed_sweep_episodes.csv',sweep)
    def summarize(rows,fields):
        result=[]
        for key in sorted({tuple(r[f] for f in fields) for r in rows}):
            g=[r for r in rows if tuple(r[f] for f in fields)==key]
            result.append(dict(zip(fields,key))|dict(n=len(g),adverse_early=sum(r['protocol_status']=='adverse_early' for r in g),**{f'mean_{m}':float(np.mean([float(r[m]) for r in g])) for m in METRICS}))
        return result
    write_csv(out/'main_summary.csv',summarize(main,('method',)))
    write_csv(out/'geometry_scenario_summary.csv',summarize(main,('geometry','scenario','method')))
    sweep_summary=summarize(sweep,('method','vmax_mps'))
    write_csv(out/'speed_sweep_summary.csv',sweep_summary)
    # Resample seeds jointly, retaining all scenarios and both geometries in each cluster.
    index={(r['method'],r['geometry'],r['scenario'],r['seed']):r for r in main}
    seeds=sorted({r['seed'] for r in main});rng=np.random.default_rng(7431)
    draws=rng.integers(0,len(seeds),size=(10000,len(seeds)))
    result=[]
    for m in META_METHODS:
        if m=='pact':continue
        for metric in METRICS:
            d=np.array([np.mean([float(index['pact',g,s,k][metric])-float(index[m,g,s,k][metric]) for g in ('straight','curve') for s in META_SCENARIOS]) for k in seeds])
            ci=np.quantile(d[draws].mean(axis=1),[.025,.975])
            result.append(dict(reference=m,metric=metric,paired_mean_difference=float(d.mean()),ci95_low=float(ci[0]),ci95_high=float(ci[1]),seed_clusters=len(seeds)))
    write_csv(out/'paired_main.csv',result)
    # Operating-point sweep, not a claim of matched actual progress.
    fig,ax=plt.subplots(figsize=(6.5,4.5),constrained_layout=True)
    for m in ('cbf_smooth','pact'):
        g=sorted([r for r in sweep_summary if r['method']==m],key=lambda r:float(r['vmax_mps']))
        ax.plot([r['mean_progress_15s_m'] for r in g],[r['mean_moving_jerk_rms'] for r in g],marker='o',label=m)
        for r in g:ax.annotate(r['vmax_mps'],(r['mean_progress_15s_m'],r['mean_moving_jerk_rms']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean progress at 15 s (m)',ylabel='Moving-step jerk RMS (m/s³)');ax.grid(alpha=.25);ax.legend();fig.savefig(out/'operating_points.pdf');fig.savefig(out/'operating_points.png',dpi=180);plt.close(fig)
    print(f'Analyzed {len(main)} main episodes and {len(sweep)-len([r for r in main if r["method"] in ("pact","cbf_smooth") and r["scenario"] in subset])} additional sweep episodes.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,default=30);a=p.parse_args();aggregate(a.out,a.seeds)
