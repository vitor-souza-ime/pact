"""MetaDrive experiment with audited geometry and identity-known route-range proxy.
Real backend must pass preflight; mock backend is used only in unit tests.
"""
import argparse,csv,gzip,hashlib,json,math,os,time
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
from pact import Params,Sample,Governor,METHODS
from pilot import SCENARIOS,write_csv,DT
from route import Route,fault_flags,audit,turn_sections,curved_exposure,obstacle_start,angle_delta,benchmark_obstacle_start
from actuator import Actuator,fit_calibration,BrakeHold,HOLD_CANDIDATES
from lateral import lateral_command,DRIFT_PER_SPEED
N_RAYS=240; SENSOR_RANGE=50.
META_METHODS=('hold','fixed_timeout','immediate_stop','cbf','cbf_dwell','cbf_smooth','pact_no_dwell','pact_latest','pact')
META_SCENARIOS=(*SCENARIOS,'long_dropout','repeated','dynamic','closing_target')

def acceleration_to_throttle(a,v):
    return Actuator().command(a,v,max(0.,v+a*DT))

def front_range(obs,half_length):
    arr=np.asarray(obs,dtype=float)
    if arr.ndim!=1 or len(arr)<N_RAYS:raise RuntimeError(f'Unexpected LiDAR observation {arr.shape}')
    rays=arr[-N_RAYS:]
    if not np.all(np.isfinite(rays)) or np.min(rays)<-1e-5 or np.max(rays)>1.00001:raise RuntimeError('Unexpected normalized LiDAR')
    angles=(np.arange(N_RAYS)*2*np.pi/N_RAYS+np.pi)%(2*np.pi)-np.pi
    mask=np.abs(angles)<=np.deg2rad(12)
    return max(0.,float(np.min(rays[mask]*SENSOR_RANGE*np.cos(angles[mask])))-half_length)

def obstacle_offset(sc,t):
    # Single scripted target, max 0.4 m/s approach for 8 s; finite motion, not reactive traffic.
    if sc=='closing_target':return -.5*max(0.,min(16.,t-10.))
    return -.4*max(0.,min(8.,t-5.)) if sc=='dynamic' else 0.

def geometry_check(geometry,curve_m,turn_rad):
    return curve_m>=4. and turn_rad>=.12 if geometry=='curve' else turn_rad<.02

def failure_flags(sc,k):
    return fault_flags('combined' if sc=='dynamic' else 'long_dropout' if sc=='closing_target' else sc,k,DT)

def episode(env,method,sc,seed,steps,spawn,output=None,capture=False,render=False,geometry='straight',calibration=None,vmax=4.,benchmark=False):
    obs,_=env.reset(seed=seed);agent=env.agent;route=Route.from_agent(agent)
    if getattr(agent,'enable_reverse',False):raise RuntimeError('Reverse unexpectedly enabled')
    if route.remaining<4.*steps*DT+8:raise RuntimeError(f'Route too short: {route.remaining:.1f} m')
    obstacle_distance=(benchmark_obstacle_start(route,geometry,seed,sc) if benchmark else obstacle_start(route,geometry,steps,DT,seed));pos,heading,lane_obj=route.at(obstacle_distance)
    obstacle=spawn(env,pos,heading,lane_obj,seed)
    rows=[];lane=front=None;collision=departure=False;progress=curve_m=turn_rad=0.;outcome='horizon';capture_status='not_requested' if not capture else 'not_reached'
    last=np.asarray(agent.position,dtype=float).copy();half_length=float(agent.LENGTH)/2
    # Physical target extent deliberately conservative: 1 m in each longitudinal direction.
    p=replace(Params(),vmax=vmax,half_vehicle=float(agent.WIDTH)/2,approach_bound=.6,drift_per_speed=DRIFT_PER_SPEED,brake=(calibration or {}).get('assumed_brake',2.5))
    gov=Governor(method,dt=DT,memory=True);monitor=Governor('pact',dt=DT,memory=True);last_a=0.
    act=Actuator(**{k:v for k,v in (calibration or {}).items() if k in ('accel_gain','brake_gain','kp','hold_brake')})
    rng=np.random.default_rng(seed+100000);ln=rng.uniform(-p.lane_error,p.lane_error,steps);rn=rng.uniform(-p.range_error,p.range_error,steps)
    try:
        obs,_,term,trunc,info=env.step([0.,-1.])
        if term or trunc:raise RuntimeError('Environment terminated during initialization')
        for k in range(steps):
            t=k*DT;agent=env.agent;abs_s,y,h,width,segment=route.project(agent.position);s=abs_s-route.origin
            p=replace(p,half_lane=width/2)
            v=float(agent.speed_km_h)/3.6;lane_bad,range_bad=failure_flags(sc,k)
            target_s=obstacle_distance+obstacle_offset(sc,t)
            target_pos,target_heading,_=route.at(target_s)
            if sc in ('dynamic','closing_target'):
                obstacle.set_position(target_pos);obstacle.set_heading_theta(target_heading)
            if hasattr(obstacle,'position') and np.linalg.norm(np.asarray(obstacle.position)[:2]-np.asarray(target_pos)[:2])>.25:raise RuntimeError('Target pose mismatch')
            measured=front_range(obs,half_length)
            gap=target_s-s-half_length-1.
            if not lane_bad:lane=Sample(y+ln[k],t,s,y)
            if not range_bad:front=Sample(gap+rn[k],t,s,y)
            # Identical independent monitor for every policy; policy-specific memory never changes its definition.
            common=monitor.bounds(t,s,y,lane,front,p);dl,sl,_,bad=common
            mh=monitor.margins(v,dl,sl,p);feasible=min(mh)>=-1e-9 and not bad
            tic=time.perf_counter_ns();d=gov.decide(t,s,y,v,lane,front,p);us=(time.perf_counter_ns()-tic)/1000
            # Look-ahead heading for curves. Route geometry and odometry are idealized for all policies.
            steer=lateral_command(route,s,agent.heading_theta,d.offset,v)
            throttle=act.command(d.acceleration,v,d.target,d.reason in ('emergency','no_robust_successor','inconsistent','missing_initial'))
            obs,_,terminated,truncated,info=env.step([steer,throttle]);agent=env.agent
            pos=np.asarray(agent.position,dtype=float);progress+=float(np.linalg.norm(pos-last));last=pos.copy()
            ss,yy,_,ww,seg_after=route.project(agent.position);next_s=ss-route.origin
            dc,dtur=curved_exposure(route,s,next_s);curve_m+=dc;turn_rad+=dtur
            hit=any(bool(info.get(key,False) or getattr(agent,key,False)) for key in ('crash_vehicle','crash_object','crash_human','crash_building','crash_sidewalk'))
            outlane=abs(yy)+p.half_vehicle>ww/2
            collision|=hit;departure|=outlane
            if hasattr(obstacle,'position') and np.linalg.norm(np.asarray(obstacle.position)[:2]-np.asarray(target_pos)[:2])>.25:raise RuntimeError('Target pose mismatch after physics step')
            nv=float(agent.speed_km_h)/3.6;actual_a=(nv-v)/DT
            true_gap=target_s-next_s-half_length-1.
            rows.append(dict(method=method,scenario=sc,seed=seed,step=k,t_s=t,segment=segment,segment_after=seg_after,route_s_m=next_s,progress_m=progress,lateral_offset_m=yy,speed_before_mps=v,speed_mps=nv,target_mps=d.target,lidar_front_m=measured,obstacle_center_route_gap_m=target_s-next_s,route_gap_m=true_gap,obstacle_s_m=target_s,curve_distance_m=curve_m,curve_turn_rad=turn_rad,ego_x_m=float(pos[0]),ego_y_m=float(pos[1]),ego_heading_rad=float(agent.heading_theta),target_x_m=float(target_pos[0]),target_y_m=float(target_pos[1]),lane_age_s=d.lane_age,range_age_s=d.range_age,range_lower_m=dl,lateral_slack_m=sl,current_stop_feasible=int(feasible),moving_infeasible=int(not feasible and v>.1),monitor_inconsistent=int(bad),policy_inconsistent=int(d.inconsistent),lane_fault=int(lane_bad),range_fault=int(range_bad),steering=steer,throttle=throttle,command_acceleration_mps2=d.acceleration,actual_acceleration_mps2=actual_a,acceleration_error_mps2=actual_a-d.acceleration,jerk_mps3=(actual_a-last_a)/DT,next_margin_long=d.next_margin_long,next_margin_lat=d.next_margin_lat,hard_feasible=int(d.hard_feasible),collision=int(hit),departure=int(outlane),decision=d.reason,decision_us=us))
            last_a=actual_a
            if render:env.render()
            if capture and k in (65,steps//2):
                try:
                    import matplotlib.pyplot as plt
                    frame=env.render(mode='topdown',window=False);path=output/f'{sc}_{method}_{seed}_step{k}.png';plt.imsave(path,frame);capture_status='saved' if path.is_file() else 'not_verified'
                except Exception as exc:capture_status='failed: '+str(exc)
            if hit or outlane:outcome='collision' if hit else 'departure';break
            if terminated or truncated:
                outcome='horizon' if k==steps-1 and truncated and not terminated else 'terminated' if terminated else 'truncated';break
        if not rows:raise RuntimeError('Empty episode')
        report=audit(rows,'combined' if sc=='dynamic' else 'long_dropout' if sc=='closing_target' else sc,steps,outcome,DT)
        return rows,dict(method=method,scenario=sc,seed=seed,vmax_mps=vmax,steps=len(rows),hard_infeasible_steps=sum(not r['hard_feasible'] for r in rows),moving_hard_infeasible_steps=sum(not r['hard_feasible'] and r['speed_before_mps']>.1 for r in rows),moving_jerk_rms=float(np.sqrt(np.mean([r['jerk_mps3']**2 for r in rows if max(r['speed_before_mps'],r['speed_mps'])>.1]))) if any(max(r['speed_before_mps'],r['speed_mps'])>.1 for r in rows) else 0.,progress_15s_m=rows[min(len(rows),150)-1]['progress_m'],time_moving_s=DT*sum(r['speed_mps']>.1 for r in rows),collision=int(collision),departure=int(departure),progress_m=progress,min_lidar_front_m=min(r['lidar_front_m'] for r in rows),min_obstacle_center_route_gap_m=min(r['obstacle_center_route_gap_m'] for r in rows),min_route_gap_m=min(r['route_gap_m'] for r in rows),curve_distance_m=curve_m,curve_turn_rad=turn_rad,geometry_exposed=int(geometry_check(geometry,curve_m,turn_rad)),obstacle_motion_m=max(r['obstacle_s_m'] for r in rows)-min(r['obstacle_s_m'] for r in rows),stop_during_fault_s=DT*sum(r['speed_mps']<.1 and (r['lane_fault'] or r['range_fault']) for r in rows),fault_steps=sum(r['lane_fault'] or r['range_fault'] for r in rows),moving_fault_steps=sum((r['lane_fault'] or r['range_fault']) and r['speed_before_mps']>.1 for r in rows),infeasible_steps=sum(not r['current_stop_feasible'] for r in rows),moving_infeasible_steps=sum(r['moving_infeasible'] for r in rows),inconsistent_steps=sum(r['monitor_inconsistent'] for r in rows),segments_visited=len({r['segment_after'] for r in rows}),p95_decision_us=float(np.percentile([r['decision_us'] for r in rows],95)),jerk_rms=float(np.sqrt(np.mean([r['jerk_mps3']**2 for r in rows]))),acceleration_mae=float(np.mean([abs(r['acceleration_error_mps2']) for r in rows])),outcome=outcome,capture_status=capture_status,obstacle_route_distance_m=obstacle_distance,route_remaining_m=route.remaining,parameters=json.dumps(asdict(p)),**report)
    finally:env.engine.clear_objects([obstacle.id])

def config_for(geometry,steps,seed,seeds,render=False,physics_step=.02):
    # First generated curve instead of a long preceding S block. Short initial exit.
    blocks=max(6,math.ceil(steps/40))
    return dict(use_render=render,map=3,map_config=dict(type='block_sequence',config=('S'*blocks if geometry=='straight' else 'C'+'S'*blocks),exit_length=12),start_seed=seed,num_scenarios=seeds,traffic_density=0.,horizon=steps+1,decision_repeat=round(DT/physics_step),physics_world_step_size=physics_step,vehicle_config=dict(enable_reverse=False,lidar=dict(num_lasers=N_RAYS,distance=SENSOR_RANGE,num_others=0)))

CALIBRATION_SCHEMA=2

def calibrate(env,out,seed,physics_step=.02):
    """Predeclared brake sweep; retain every attempt. No state reset during braking."""
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    records=[];attempts=[]
    def save(c):
        c.update(schema=CALIBRATION_SCHEMA,seed=seed,physics_step=physics_step,decision_repeat=round(DT/physics_step),attempts=attempts)
        if records:write_csv(out/'calibration_steps.csv',records)
        (out/'calibration.json').write_text(json.dumps(c,indent=2,allow_nan=False),encoding='utf-8')
        return c
    for hold_power in HOLD_CANDIDATES:
        samples=[];trials=[];braking=[]
        try:
            for power in (.25,.45,.65):
                env.reset(seed=seed);route=Route.from_agent(env.agent);hold=BrakeHold(hold_power);trial=[]
                for k in range(130):
                    v=float(env.agent.speed_km_h)/3.6
                    if k<35:u=power if v<4. else 0.
                    else:
                        hcmd=hold.command(v,True);u=-1. if hcmd is None else hcmd
                    abs_s,y,_,_,_=route.project(env.agent.position);steer=lateral_command(route,abs_s-route.origin,env.agent.heading_theta,y,v)
                    before=np.asarray(env.agent.position,dtype=float)[:2].copy()
                    _,_,term,trunc,info=env.step([steer,u]);nv=float(env.agent.speed_km_h)/3.6;a=(nv-v)/DT
                    after=np.asarray(env.agent.position,dtype=float)[:2]
                    if not all(math.isfinite(float(z)) for z in (v,nv,a,*after)):raise RuntimeError('Nonfinite calibration measurement')
                    r=dict(hold_power=hold_power,power=power,step=k,command=u,speed_before=v,speed_after=nv,acceleration=a,x_m=float(after[0]),y_m=float(after[1]),travel_m=float(np.linalg.norm(after-before)),hold_active=int(hold.active),terminated=int(term),truncated=int(trunc))
                    samples.append((u,v,a));records.append(r);trial.append(r)
                    if term or trunc:raise RuntimeError('Calibration terminated early')
                    if any(bool(info.get(key,False)) for key in ('crash_vehicle','crash_object','crash_human','crash_building','crash_sidewalk')):raise RuntimeError('Collision during calibration')
                # Net braking over contiguous windows, including any increase in speed.
                for j in range(35,len(trial)-2):
                    w=trial[j:j+3]
                    if all(r['command']<=-.99 and r['speed_before']>.5 for r in w):
                        braking.append((w[0]['speed_before']-w[-1]['speed_after'])/(3*DT))
                tail=trial[-40:]
                trials.append(dict(power=power,max_hold_speed=max(r['speed_after'] for r in tail),hold_travel_m=sum(r['travel_m'] for r in tail),peak_speed=max(r['speed_after'] for r in trial[:35])))
            c=fit_calibration(samples)
            if not braking:raise RuntimeError('Insufficient full-brake windows above 0.5 m/s')
            c['assumed_brake']=min(2.5,float(np.percentile(braking,10))*.8)
            c['max_hold_speed']=max(r['max_hold_speed'] for r in trials)
            c['max_hold_travel_m']=max(r['hold_travel_m'] for r in trials)
            c['hold_brake']=hold_power
            checks={'brake_bound':c['assumed_brake']>=.5,'hold_speed':c['max_hold_speed']<.15,'hold_travel':c['max_hold_travel_m']<.20,'excitation':min(r['peak_speed'] for r in trials)>=.5}
            c['passed']=all(checks.values());c['failed_checks']=[k for k,v in checks.items() if not v]
        except Exception as exc:
            c=dict(passed=False,hold_brake=hold_power,error=f'{type(exc).__name__}: {exc}')
        attempts.append(dict(c,trials=trials,full_brake_windows=len(braking)))
        save(dict(c));print('Calibration candidate:',json.dumps(c,allow_nan=False),flush=True)
        if c['passed']:
            print(f'Calibration diagnostics: {out}',flush=True);return save(c)
        if 'error' in c and any(x in c['error'] for x in ('terminated early','Collision during','Nonfinite')):break
    c=dict(passed=False,failed_checks=['no_candidate_passed'],hold_candidates=list(HOLD_CANDIDATES))
    print(f'Calibration diagnostics: {out}',flush=True);return save(c)

def preflight_checks(e,geometry,sc):
    return dict(complete=e['protocol_status']=='complete',geometry=bool(e['geometry_exposed']),moving_fault_steps=e['moving_fault_steps']>=10,no_collision=not e['collision'],no_departure=not e['departure'],consistent=not e['inconsistent_steps'],moving_feasible=not e['moving_infeasible_steps'],target_motion=(e['obstacle_motion_m']>=2.9 if sc=='dynamic' else e['obstacle_motion_m']>=7.8 if sc=='closing_target' else True))

def preflight_pass(e,rows,geometry,sc):
    return all(preflight_checks(e,geometry,sc).values())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=2);ap.add_argument('--seed',type=int,default=2200);ap.add_argument('--steps',type=int,default=300);ap.add_argument('--out',default='results/metadrive');ap.add_argument('--render',action='store_true');ap.add_argument('--capture',action='store_true');ap.add_argument('--preflight',action='store_true');ap.add_argument('--calibrate',action='store_true');ap.add_argument('--calibration',default='results/calibration/calibration.json');ap.add_argument('--method',choices=(*METHODS,'all'),default='all');ap.add_argument('--scenario',choices=(*META_SCENARIOS,'all'),default='all');ap.add_argument('--map',choices=('straight','curve'),default='straight');ap.add_argument('--benchmark',action='store_true');ap.add_argument('--compact',action='store_true');ap.add_argument('--vmax',type=float,default=4.);ap.add_argument('--sweep',action='store_true');a=ap.parse_args()
    if not 0<a.vmax<=4:ap.error('vmax must be in (0, 4]')
    if a.steps<150 or a.seeds<1:ap.error('steps >=150, seeds >=1')
    try:
        from metadrive.envs.metadrive_env import MetaDriveEnv
        from metadrive.component.static_object.traffic_object import TrafficWarning
    except ImportError as exc:raise SystemExit('MetaDrive not available. '+str(exc))
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if a.calibrate:
        # Numerical integration fallback changes physics substep, never the 10 Hz decision rate.
        # Selected configuration is frozen and shared by all methods.
        modes=[];c={}
        for dt_phys in (.02,.01,.005):
            env=None;trial_dir=out/f'physics_{dt_phys:g}';trial_dir.mkdir(exist_ok=True)
            try:
                env=MetaDriveEnv(config_for('straight',150,a.seed,1,physics_step=dt_phys));c=calibrate(env,trial_dir,a.seed,dt_phys)
            except Exception as exc:
                c=dict(passed=False,schema=CALIBRATION_SCHEMA,physics_step=dt_phys,error=f'{type(exc).__name__}: {exc}')
                (trial_dir/'calibration.json').write_text(json.dumps(c,indent=2))
            finally:
                if env is not None:env.close()
            modes.append(dict(physics_step=dt_phys,passed=bool(c.get('passed')),diagnostics=trial_dir.name))
            c['physics_modes']=modes
            (out/'calibration.json').write_text(json.dumps(c,indent=2,allow_nan=False),encoding='utf-8')
            if (trial_dir/'calibration_steps.csv').exists():
                import shutil
                shutil.copy2(trial_dir/'calibration_steps.csv',out/'calibration_steps.csv')
            if c.get('passed'):break
            if 'error' in c and not c.get('attempts'):break
        if not c.get('passed'):raise SystemExit(f'Calibration FAIL: {out / "calibration.json"}')
        print('Calibration PASS',c);return
    c=json.loads(Path(a.calibration).read_text());
    if not c.get('passed') or c.get('schema')!=CALIBRATION_SCHEMA:raise SystemExit('Calibration not approved or stale')
    cfg=config_for(a.map,a.steps,a.seed,a.seeds,a.render,physics_step=c['physics_step']);env=MetaDriveEnv(cfg)
    methods=('pact',) if a.preflight else ('cbf_smooth','pact') if a.sweep else META_METHODS if a.method=='all' else (a.method,)
    scenarios=('repeated','dynamic','closing_target') if a.preflight and a.benchmark else ('repeated','dynamic') if a.preflight and a.scenario=='all' else ('nominal','combined','repeated','closing_target') if a.sweep else META_SCENARIOS if a.scenario=='all' else (a.scenario,)
    seeds=[a.seed] if a.preflight else list(range(a.seed,a.seed+a.seeds))
    def spawn(env,pos,h,lane,seed):return env.engine.spawn_object(TrafficWarning,position=pos,heading_theta=h,lane=lane,static=True,random_seed=seed)
    config=dict(benchmark=a.benchmark,compact=a.compact,vmax_mps=a.vmax,backend='metadrive_identity_known_route_proxy',config=cfg,methods=list(methods),scenarios=list(scenarios),seeds=seeds,steps=a.steps,preflight=a.preflight,range_memory=True,calibration=c,map_type=a.map,code_sha256={p:hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in ('pact.py','baseline.py','metadrive_pilot.py','route.py','actuator.py','lateral.py')})
    config=json.loads(json.dumps(config));cp=out/'config.json';cases=out/'cases';cases.mkdir(exist_ok=True);episodes=[];allrows=[];checks=[]
    try:
        if cp.exists() and json.loads(cp.read_text())!=config:raise RuntimeError('Output configuration differs; choose fresh --out')
        cp.write_text(json.dumps(config,indent=2))
        for sc in scenarios:
            for seed in seeds:
                for method in methods:
                    key=f'{sc}_{seed}_{method}';log=cases/(key+('.csv.gz' if a.compact else '.csv'));done=cases/(key+'.json')
                    if done.exists() and log.exists() and not a.preflight:
                        e=json.loads(done.read_text());
                        with (gzip.open(log,'rt',newline='',encoding='utf-8') if a.compact else log.open(newline='',encoding='utf-8')) as f:rows=list(csv.DictReader(f))
                        if e['protocol_status']!='invalid' and e.get('method')==method and e.get('scenario')==sc and e.get('seed')==seed and e.get('vmax_mps')==a.vmax and len(rows)==e['steps'] and e.get('csv_sha256')==hashlib.sha256(log.read_bytes()).hexdigest():episodes.append(e);allrows.extend(rows if not a.compact else []);print('Resumed '+key,flush=True);continue
                    rows,e=episode(env,method,sc,seed,a.steps,spawn,out,a.capture and (a.preflight or method=='pact' and seed==seeds[0]),a.render,a.map,c,a.vmax,a.benchmark)
                    tmp=log.with_suffix('.tmp')
                    if a.compact:
                        with gzip.open(tmp,'wt',newline='',encoding='utf-8',compresslevel=3) as f:
                            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                    else:write_csv(tmp,rows)
                    os.replace(tmp,log);e['csv_sha256']=hashlib.sha256(log.read_bytes()).hexdigest();tmp=done.with_suffix('.tmp');tmp.write_text(json.dumps(e));os.replace(tmp,done)
                    allrows.extend(rows if not a.compact else []);episodes.append(e);print(f'{key}: {e["steps"]} steps; curve={e["curve_distance_m"]:.2f} m; turn={e["curve_turn_rad"]:.3f} rad; infeasible={e["moving_infeasible_steps"]}; {e["protocol_status"]}',flush=True)
                    if a.preflight:
                        criteria=preflight_checks(e,a.map,sc);passed=all(criteria.values());checks.append(dict(passed=passed,criteria=criteria,episode=e));(out/'preflight.json').write_text(json.dumps(dict(passed=all(x['passed'] for x in checks) and len(checks)==len(scenarios),checks=checks),indent=2))
                        print('Preflight criteria:',json.dumps(criteria),flush=True)
                    if e['protocol_status']=='invalid':raise RuntimeError('Protocol check failed; saved diagnostic; batch stopped')
        if not a.compact:write_csv(out/'steps.csv',allrows)
        write_csv(out/'episodes.csv',episodes)
        from metadrive_plots import generate
        generate(out)
        if a.preflight and not all(x['passed'] for x in checks):raise RuntimeError('Preflight FAIL; all independent cases saved, see criteria in preflight.json. No batch executed.')
        print('Preflight PASS' if a.preflight else 'Batch completed; inspect adverse outcomes and geometry exposure.')
    finally:env.close()
if __name__=='__main__':main()
