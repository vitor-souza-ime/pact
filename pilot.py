"""Small deterministic closed-loop kinematic experiment. Not a real-world benchmark."""
import argparse,csv,json,math,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from pact import Params,Sample,Governor,METHODS

DT=.1
SCENARIOS=('nominal','lane_dropout','range_freeze','combined')
STRESS=('early_obstacle','long_dropout','late_freeze','repeated','dynamic','odom_bias','narrow','weak_brake')
ENDURANCE=('endurance',)

def write_csv(path, rows):
    if not rows: raise ValueError('empty output '+str(path))
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def simulate(method, scenario, seed, steps=200, p=Params(), memory=True, actuator_scale=1.0):
    from dataclasses import replace
    rng=np.random.default_rng(seed)
    if scenario=='narrow':p=replace(p,half_lane=1.45)
    if scenario=='weak_brake':p=replace(p,brake=1.5)
    lane_noise=rng.uniform(-p.lane_error,p.lane_error,steps)
    range_noise=rng.uniform(-p.range_error,p.range_error,steps)
    disturbances=rng.uniform(-.025,.025,steps)
    obstacle_x=(24. if scenario=='early_obstacle' else 37.)+rng.uniform(-1.,1.)
    obstacle_initial=obstacle_x
    x,y,v=0.,rng.uniform(-.12,.12),0.
    bias=rng.uniform(-p.odom_growth,p.odom_growth) if scenario=='odom_bias' else 0.
    lane=front=None; rows=[]; collision=False; departed=False
    gov=Governor(method,dt=DT,memory=memory)
    prev_a=0.
    for k in range(steps):
        t=k*DT
        lane_bad=scenario in ('lane_dropout','combined','early_obstacle','dynamic','odom_bias','narrow','weak_brake') and 4<=t<8
        range_bad=scenario in ('range_freeze','combined','early_obstacle','dynamic','odom_bias','narrow','weak_brake') and 5<=t<9
        if scenario=='long_dropout':lane_bad=range_bad=3<=t<13
        if scenario=='late_freeze':range_bad=8<=t<15
        if scenario=='repeated':lane_bad=2<=t<15 and k%20>=3;range_bad=3<=t<16 and k%25>=4
        object_v=-p.approach_bound if (5<=t<9 or scenario=='dynamic' and 2<=t<13) else 0.
        if scenario=='endurance':
            phase=k%200
            lane_bad=40<=phase<80 or 140<=phase<150
            range_bad=50<=phase<90 or 150<=phase<180
            # Same target, bounded motion; no target teleport or resets.
            object_v=p.approach_bound*(.6+.4*math.sin(2*math.pi*t/20)) if phase<160 else 0.
        gap=obstacle_x-x; odom=x*(1+bias)
        if not lane_bad: lane=Sample(y+lane_noise[k],t,odom,y)
        if not range_bad: front=Sample(max(0.,gap+range_noise[k]),t,odom,y)
        tic=time.perf_counter_ns(); d=gov.decide(t,odom,y,v,lane,front,p); us=(time.perf_counter_ns()-tic)/1000.
        a=float(np.clip(d.acceleration,-p.brake,1.6))*actuator_scale
        nv=max(0.,v+a*DT); dx=(v+nv)*DT/2
        dy=float(np.clip(-.9*d.offset,-.35,.35))*DT + (disturbances[k]+.025*nv)*DT
        nx=x+dx; ny=y+dy; obstacle_x+=object_v*DT
        true_gap=obstacle_x-nx
        hit=true_gap<=0.; out=abs(ny)+p.half_vehicle>p.half_lane
        collision|=hit; departed|=out
        rows.append(dict(method=method,scenario=scenario,seed=seed,step=k,t_s=round(t,5),x_m=nx,y_m=ny,speed_mps=nv,target_mps=d.target,acceleration_mps2=a,jerk_mps3=(a-prev_a)/DT,true_gap_m=true_gap,lane_age_s=d.lane_age,range_age_s=d.range_age,range_lower_m=d.range_lower,lateral_slack_m=d.lateral_slack,current_stop_feasible=int(d.current_stop_feasible),moving_infeasible=int(not d.current_stop_feasible and v>.1),next_margin_long=d.next_margin_long,next_margin_lat=d.next_margin_lat,hard_feasible=int(d.hard_feasible),inconsistent=int(d.inconsistent),lane_fault=int(lane_bad),range_fault=int(range_bad),collision=int(hit),departure=int(out),decision=d.reason,decision_us=us))
        x,y,v=nx,ny,nv;prev_a=a
        if hit or out: break
    summary=dict(method=method,scenario=scenario,seed=seed,steps=len(rows),collision=int(collision),departure=int(departed),progress_m=x,min_gap_m=min(r['true_gap_m'] for r in rows),min_lateral_margin_m=min(p.half_lane-p.half_vehicle-abs(r['y_m']) for r in rows),stop_during_fault_s=DT*sum(r['speed_mps']<.1 and (r['lane_fault'] or r['range_fault']) for r in rows),infeasible_steps=sum(not r['current_stop_feasible'] for r in rows),moving_infeasible_steps=sum(r['moving_infeasible'] for r in rows),inconsistent_steps=sum(r['inconsistent'] for r in rows),jerk_rms=float(np.sqrt(np.mean([r['jerk_mps3']**2 for r in rows]))),p95_decision_us=float(np.percentile([r['decision_us'] for r in rows],95)),initial_obstacle_m=obstacle_initial)
    return rows,summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--steps',type=int,default=200);ap.add_argument('--out',default='results/pilot');ap.add_argument('--seed',type=int,default=42);ap.add_argument('--stress',action='store_true');ap.add_argument('--latest-only',action='store_true');a=ap.parse_args()
    if a.seeds<1 or a.steps<100: ap.error('seeds >= 1; steps >= 100')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];episodes=[];p=Params()
    scenarios=SCENARIOS+STRESS if a.stress else SCENARIOS
    for sc in scenarios:
        for seed in range(a.seed,a.seed+a.seeds):
            for m in METHODS:
                r,e=simulate(m,sc,seed,a.steps,p,memory=not a.latest_only);rows+=r;episodes.append(e)
    write_csv(out/'steps.csv',rows);write_csv(out/'episodes.csv',episodes)
    grouped=[]
    for sc in (*scenarios,'all'):
        for m in METHODS:
            group=[e for e in episodes if e['method']==m and (sc=='all' or e['scenario']==sc)]
            grouped.append(dict(scenario=sc,method=m,n=len(group),collisions=sum(e['collision'] for e in group),departures=sum(e['departure'] for e in group),mean_progress_m=float(np.mean([e['progress_m'] for e in group])),mean_stop_fault_s=float(np.mean([e['stop_during_fault_s'] for e in group])),worst_gap_m=min(e['min_gap_m'] for e in group),mean_infeasible_steps=float(np.mean([e['infeasible_steps'] for e in group])),moving_infeasible_steps=sum(e['moving_infeasible_steps'] for e in group),mean_jerk_rms=float(np.mean([e['jerk_rms'] for e in group])),inconsistent_steps=sum(e['inconsistent_steps'] for e in group)))
    write_csv(out/'summary.csv',grouped)
    (out/'config.json').write_text(json.dumps(dict(backend='synthetic_kinematic',dt=DT,steps=a.steps,seeds=list(range(a.seed,a.seed+a.seeds)),parameters=asdict(p),scenarios=scenarios,methods=METHODS,memory=not a.latest_only,actuator_scale=1.0,governor=dict(dwell_s=3.0,contraction_per_s=1.5,release_jerk_limit=3.0)),indent=2),encoding='utf-8')
    from plots import generate
    generate(out)
    print(f'{len(episodes)} episodes; {len(rows)} steps; output: {out.resolve()}')
    for g in grouped:
        if g['scenario']=='all': print(g)
if __name__=='__main__':main()
