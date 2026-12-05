import csv,gzip
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def generate(out):
    out=Path(out)
    with (out/'episodes.csv').open(newline='') as f:episodes=list(csv.DictReader(f))
    methods=list(dict.fromkeys(e['method'] for e in episodes)); summary=[]
    for m in methods:
        group=[e for e in episodes if e['method']==m]; valid=[e for e in group if e['protocol_status']!='invalid']; full=[e for e in valid if e['complete_fault_windows']=='1']
        summary.append(dict(method=m,n=len(group),complete=sum(e['protocol_status']=='complete' for e in group),early_adverse=sum(e['protocol_status']=='adverse_early' for e in group),invalid=len(group)-len(valid),collisions=sum(int(e['collision']) for e in valid),departures=sum(int(e['departure']) for e in valid),full_fault_windows=len(full),mean_progress_m=np.mean([float(e['progress_m']) for e in valid]) if valid else '',mean_stop_during_fault_s=np.mean([float(e['stop_during_fault_s']) for e in full]) if full else '',moving_infeasible_steps=sum(int(e['moving_infeasible_steps']) for e in valid),geometry_exposed=sum(int(e['geometry_exposed']) for e in valid),worst_route_gap_m=min((float(e['min_route_gap_m']) for e in valid),default=''),worst_lidar_front_m=min((float(e['min_lidar_front_m']) for e in valid),default=''),mean_jerk_rms=np.mean([float(e['jerk_rms']) for e in valid]) if valid else '',mean_acceleration_mae=np.mean([float(e['acceleration_mae']) for e in valid]) if valid else ''))
    from pilot import write_csv
    write_csv(out/'summary.csv',summary)
    seed=min(int(r['seed']) for r in episodes);sc='combined' if any(r['scenario']=='combined' for r in episodes) else episodes[0]['scenario']
    rows=[]
    if (out/'steps.csv').exists():
        with (out/'steps.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    else:
        for m in methods:
            case=out/'cases'/f'{sc}_{seed}_{m}.csv.gz'
            if case.exists():
                with gzip.open(case,'rt',newline='',encoding='utf-8') as f:rows.extend(csv.DictReader(f))
    fig,ax=plt.subplots(3,1,figsize=(9,8),sharex=True,constrained_layout=True)
    for m in methods:
        rr=[r for r in rows if r['method']==m and r['scenario']==sc and int(r['seed'])==seed]
        if not rr:continue
        t=[float(r['t_s']) for r in rr]
        for a,key in zip(ax,['speed_mps','route_gap_m','route_s_m']):a.plot(t,[float(r[key]) for r in rr],label=m)
    for a,label in zip(ax,['Speed (m/s)','Route clearance proxy (m)','Route progress (m)']):a.set_ylabel(label);a.grid(alpha=.25)
    ax[0].legend();ax[-1].set_xlabel('Simulation time (s)');fig.suptitle(f'MetaDrive | {sc} | seed {seed}');fig.savefig(out/'trace.png',dpi=160);fig.savefig(out/'trace.pdf');plt.close(fig)
