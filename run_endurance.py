"""Long synthetic episodes with one identity-stable moving target."""
import argparse,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from pilot import simulate,write_csv,DT
from pact import METHODS,Params

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--seed',type=int,default=1800);ap.add_argument('--out',default='results/endurance');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);episodes=[];traces=[]
    for duration in (60,300):
        for seed in range(a.seed,a.seed+a.seeds):
            for method in METHODS:
                r,e=simulate(method,'endurance',seed,steps=round(duration/DT));e['duration_requested_s']=duration;e['duration_executed_s']=e['steps']*DT;episodes.append(e)
                if seed==a.seed: traces.extend(dict(duration_requested_s=duration,**x) for x in r)
    write_csv(out/'episodes.csv',episodes);write_csv(out/'example_steps.csv',traces)
    summary=[]
    for duration in (60,300):
        for m in METHODS:
            g=[e for e in episodes if e['method']==m and e['duration_requested_s']==duration]
            summary.append(dict(duration_s=duration,method=m,n=len(g),collisions=sum(e['collision'] for e in g),departures=sum(e['departure'] for e in g),moving_infeasible_steps=sum(e['moving_infeasible_steps'] for e in g),mean_progress_m=np.mean([e['progress_m'] for e in g]),mean_jerk_rms=np.mean([e['jerk_rms'] for e in g]),worst_gap_m=min(e['min_gap_m'] for e in g)))
    write_csv(out/'summary.csv',summary);(out/'config.json').write_text(json.dumps(dict(dt=DT,seeds=list(range(a.seed,a.seed+a.seeds)),durations_s=[60,300],parameters=asdict(Params()),methods=METHODS,scenario='endurance',trace_policy='first seed each duration; all episode summaries'),indent=2));print(len(episodes),'episodes',sum(e['steps'] for e in episodes),'steps')
if __name__=='__main__':main()
