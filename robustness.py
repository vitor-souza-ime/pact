"""Additional diagnostics; no claim of MetaDrive or hardware equivalence."""
import csv,json
from pathlib import Path
import numpy as np
from pilot import simulate,write_csv
from pact import METHODS

def main():
    out=Path('results/local/robustness');out.mkdir(parents=True,exist_ok=True)
    cases=[];rows=[];episodes=[]
    # Latest-only matches the information model of the unassociated ray adapter.
    for sc in ('nominal','combined','dynamic','long_dropout'):
        for seed in range(1900,1906):
            for m in METHODS:cases.append(('latest_only',m,sc,seed,False,1.))
    # Stress only: actuator mismatch deliberately violates nominal model assumptions.
    for scale in (.7,1.3):
        for sc in ('combined','dynamic','early_obstacle','weak_brake'):
            for seed in range(2000,2005):
                for m in ('pact','cbf_dwell','cbf','cbf_smooth'):cases.append(('gain_'+str(scale),m,sc,seed,True,scale))
    for test,m,sc,seed,mem,scale in cases:
        r,e=simulate(m,sc,seed,memory=mem,actuator_scale=scale)
        rows.extend(dict(test=test,**x) for x in r);e.update(test=test,memory=int(mem),actuator_scale=scale);yielded=e
        # Keep deterministic order and complete raw logs.
        episodes.append(yielded)
    write_csv(out/'steps.csv',rows);write_csv(out/'episodes.csv',episodes)
    summary=[]
    for test in sorted({e['test'] for e in episodes}):
        for m in METHODS:
            es=[e for e in episodes if e['test']==test and e['method']==m]
            if not es:continue
            summary.append(dict(test=test,method=m,n=len(es),collisions=sum(e['collision'] for e in es),departures=sum(e['departure'] for e in es),moving_infeasible_steps=sum(e['moving_infeasible_steps'] for e in es),worst_gap_m=min(e['min_gap_m'] for e in es),mean_jerk_rms=np.mean([e['jerk_rms'] for e in es]),mean_stop_fault_s=np.mean([e['stop_during_fault_s'] for e in es]),mean_progress_m=np.mean([e['progress_m'] for e in es])))
    write_csv(out/'summary.csv',summary);(out/'config.json').write_text(json.dumps(dict(cases=len(cases),description='latest-only and deliberately misspecified actuator; diagnostics, not held-out main benchmark'),indent=2))
    print(len(episodes),'episodes',len(rows),'steps');[print(e) for e in summary]
if __name__=='__main__':main()
