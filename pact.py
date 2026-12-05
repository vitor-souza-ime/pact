"""PACT: discrete robust predecessor governor, with interval memory.
Conditional model-based supervisor; not a certified vehicle safety system.
"""
from dataclasses import dataclass, replace
import math
from baseline import Params, Sample, Decision, stop_distance, stop_time, decide as baseline_decide

METHODS=('hold','fixed_timeout','immediate_stop','cbf','cbf_dwell','pact_no_dwell','pact','cbf_smooth','pact_latest')
@dataclass(frozen=True)
class GovernorDecision(Decision):
    acceleration: float=0.
    margin_long: float=math.nan
    margin_lat: float=math.nan
    next_margin_long: float=math.nan
    next_margin_lat: float=math.nan
    hard_feasible: bool=False
    inconsistent: bool=False

class Governor:
    def __init__(self, method, dt=.1, memory=True, accel=1.6, contraction=1.5, dwell=3.0):
        if method not in METHODS: raise ValueError(method)
        self.method=method; self.dt=dt; self.memory=memory; self.accel=accel; self.contraction=contraction; self.dwell=dwell
        self.last_a=0.;self.state=None;self.inconsistent=False
    def bounds(self,t,s,y,lane,front,p,latest_only=False):
        if lane is None or front is None:return None
        if not all(math.isfinite(float(z)) for z in (t,s,y,lane.t,front.t,lane.value,front.value,lane.s,front.s,lane.y,front.y)):
            raise ValueError('nonfinite observation')
        if min(t-lane.t,t-front.t)<-1e-8:raise ValueError('future sample')
        def r_interval(z):
            age=t-z.t; ds=s-z.s; err=p.range_error+p.approach_bound*age+p.odom_growth*abs(ds)
            return z.value-ds-err,z.value-ds+err
        def l_interval(z):
            age=t-z.t;ds=abs(s-z.s);err=p.lane_error+p.lane_growth*age+p.odom_growth*ds
            e=z.value+y-z.y;return e-err,e+err
        ri,li=r_interval(front),l_interval(lane)
        if self.memory and not latest_only:
            if self.state is None:
                self.state=(t,s,y,lane.t,front.t,*ri,*li)
            else:
                pt,ps,py,lt,rt,rl,ru,el,eu=self.state
                if t<pt-1e-9 or lane.t<lt-1e-9 or front.t<rt-1e-9:raise ValueError('out-of-order sample')
                dt=t-pt;ds=s-ps;dy=y-py
                er=p.approach_bound*dt+p.odom_growth*abs(ds);ee=p.lane_growth*dt+p.odom_growth*abs(ds)
                rl,ru=rl-ds-er,ru-ds+er;el,eu=el+dy-ee,eu+dy+ee
                if front.t>rt+1e-9:rl,ru=max(rl,ri[0]),min(ru,ri[1])
                if lane.t>lt+1e-9:el,eu=max(el,li[0]),min(eu,li[1])
                self.state=(t,s,y,lane.t,front.t,rl,ru,el,eu)
            _,_,_,_,_,rl,ru,el,eu=self.state
            self.inconsistent|=rl>ru+1e-9 or el>eu+1e-9
            inconsistent=self.inconsistent
        else:
            rl,ru=ri;el,eu=li;inconsistent=rl>ru+1e-9 or el>eu+1e-9
        d=rl-p.range_buffer; slack=p.half_lane-p.half_vehicle-p.lateral_buffer-max(abs(el),abs(eu))
        return d,slack,(el+eu)/2,inconsistent
    @staticmethod
    def margins(v,d,l,p):
        sd=stop_distance(v,p); st=stop_time(v,p)
        return (d-(1+p.odom_growth)*sd-p.approach_bound*st,
                l-(p.drift_base+p.lane_growth)*st-(p.drift_per_speed+p.odom_growth)*sd)
    def successor(self,v,u,d,l,p):
        dx=self.dt*(v+u)/2
        dn=d-(1+p.odom_growth)*dx-p.approach_bound*self.dt
        ln=l-(p.drift_base+p.lane_growth)*self.dt-(p.drift_per_speed+p.odom_growth)*dx
        return self.margins(u,dn,ln,p)
    def decide(self,t,s,y,v,lane,front,p=Params()):
        v=max(0.,float(v)); dt=self.dt
        b=self.bounds(t,s,y,lane,front,p)
        if b is None:
            self.last_a=-p.brake
            return GovernorDecision(0.,'missing_initial',math.nan,math.nan,math.nan,math.nan,False,0.,-p.brake)
        d_common,l_common,offset,bad=b; al=t-lane.t;ar=t-front.t
        h_common=self.margins(v,d_common,l_common,p)
        d,l=d_common,l_common
        if self.method in ('cbf','cbf_dwell','cbf_smooth','pact_latest'):
            d,l,offset,bad_latest=self.bounds(t,s,y,lane,front,p,latest_only=True);bad=bad_latest
        reserve=p.approach_bound*self.dwell if self.method in ('pact','cbf_dwell','cbf_smooth','pact_latest') else 0.
        d-=reserve
        h=self.margins(v,d,l,p); lo=max(0.,v-p.brake*dt);hi=max(lo,min(p.vmax,v+self.accel*dt))
        def valid(u,floor=(0.,0.)):
            h1=self.successor(v,u,d,l,p)
            return h1[0]>=floor[0]-1e-10 and h1[1]>=floor[1]-1e-10
        hard=valid(lo) and not bad
        current=min(h)>=-1e-9 and not bad
        if self.method not in ('pact','pact_no_dwell','cbf','cbf_dwell','cbf_smooth','pact_latest'):
            old=baseline_decide(self.method,t,s,y,v,lane,front,p)
            a=max(-p.brake,min(self.accel,(old.target-v)/dt)); u=max(0.,v+a*dt)
            # Common independent robust monitor, same definitions for all methods.
            hn=self.successor(v,u,d_common,l_common,p);self.last_a=a
            return GovernorDecision(old.target,old.reason,al,ar,d_common,l_common,min(h_common)>=-1e-9 and not bad,old.offset,a,*h_common,*hn,hard,bad)
        if not hard or not current:
            u=lo;reason='inconsistent' if bad else 'emergency' if not current else 'no_robust_successor'
        else:
            def cap(floor):
                if not valid(lo,floor):return None
                if valid(hi,floor):return hi
                a,b=lo,hi
                for _ in range(22):
                    m=(a+b)/2
                    if valid(m,floor):a=m
                    else:b=m
                return a
            safe=cap((0.,0.))
            # Discrete barrier contraction (soft when it conflicts with hard safety).
            # CBF comparator uses latest-only bounds and the same hard predecessor,
            # but no predictive soft contraction or acceleration smoothing.
            if self.method in ('pact','pact_no_dwell','pact_latest','cbf_smooth'):
                floor=tuple(max(0.,z)*(max(0.,1-self.contraction*dt)) for z in h)
                smooth=cap(floor)
                if self.method!='cbf_smooth' and smooth is not None:safe=min(safe,smooth)
                nominal=min(self.accel,max(-p.brake,(p.vmax-v)/.5))
                nominal=min(nominal,self.last_a+3.*dt) # limit release/acceleration jerk; braking safety overrides
                u=min(safe,max(lo,v+nominal*dt))
            else:u=safe
            reason='limited' if u<hi-1e-5 else 'nominal'
        a=(u-v)/dt;self.last_a=a;hn=self.successor(v,u,d_common,l_common,p)
        return GovernorDecision(u,reason,al,ar,d_common,l_common,min(h_common)>=-1e-9 and not bad,offset,a,*h_common,*hn,hard,bad)

def decide(method,t,s,y,v,lane,front,p=Params()):
    """Stateless convenience only; persistent Governor required for memory."""
    return Governor(method).decide(t,s,y,v,lane,front,p)
