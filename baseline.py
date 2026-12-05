"""Reference policies and shared physical parameters, SI units."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Params:
    vmax: float = 4.0
    brake: float = 2.5  # assumed lower bound on available braking; calibrate per platform
    reaction: float = 0.2
    half_lane: float = 1.75
    half_vehicle: float = 0.85
    lateral_buffer: float = 0.15
    range_buffer: float = 0.6
    range_error: float = 0.15
    lane_error: float = 0.06
    approach_bound: float = 0.6  # unobserved obstacle motion toward ego, m/s
    lane_growth: float = 0.055 # uncertainty growth, m/s
    odom_growth: float = 0.012 # uncertainty growth, m/m
    drift_base: float = 0.025 # future lateral residual bound, m/s
    drift_per_speed: float = 0.035 # future lateral residual per m travelled
    timeout: float = 1.0

@dataclass(frozen=True)
class Sample:
    value: float
    t: float
    s: float
    y: float

@dataclass(frozen=True)
class Decision:
    target: float
    reason: str
    lane_age: float
    range_age: float
    range_lower: float
    lateral_slack: float
    current_stop_feasible: bool
    offset: float

METHODS = ('hold', 'fixed_timeout', 'immediate_stop')

def stop_distance(v,p):
    return v*p.reaction+v*v/(2*p.brake)

def stop_time(v,p):
    return p.reaction+v/p.brake

def decide(method, t, s, y, v, lane, front, p=Params()):
    if method not in METHODS: raise ValueError(method)
    if lane is None or front is None:
        return Decision(0.,'missing_initial',math.nan,math.nan,math.nan,math.nan,False,0.)
    if min(t-lane.t,t-front.t)<-1e-8: raise ValueError('future sample')
    al=max(0.,t-lane.t); ar=max(0.,t-front.t)
    travel=max(0.,s-front.s)
    lane_travel=abs(s-lane.s)
    offset=lane.value+(y-lane.y)
    # Shared nominal controller uses odometry-compensated range and lane offset.
    d=front.value-travel-p.range_error-p.range_buffer
    slack=p.half_lane-p.half_vehicle-p.lateral_buffer-abs(offset)-p.lane_error
    def feasible(u):
        return d>=stop_distance(u,p) and slack>=0
    current=feasible(v)
    if method=='immediate_stop' and max(al,ar)>1e-6:
        return Decision(0.,'stale_stop',al,ar,d,slack,current,offset)
    if method=='fixed_timeout' and max(al,ar)>=p.timeout-1e-9:
        return Decision(0.,'timeout',al,ar,d,slack,current,offset)
    if not feasible(0.): target=0.
    elif feasible(p.vmax): target=p.vmax
    else:
        lo,hi=0.,p.vmax
        for _ in range(24):
            mid=(lo+hi)/2
            if feasible(mid): lo=mid
            else: hi=mid
        target=lo
    # Even if a lower target is feasible, an already infeasible current state requires braking now.
    if not current: target=0.
    reason='brake' if target<0.05 else ('limited' if target<p.vmax-0.05 else 'nominal')
    return Decision(target,reason,al,ar,d,slack,current,offset)
