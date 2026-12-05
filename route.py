"""Route coordinate adapter; fixed reference lane index, continuous route arc length."""
import math
import numpy as np

class Route:
    def __init__(self, lanes, position):
        self.lanes=list(lanes)
        if not self.lanes: raise ValueError('Empty route')
        self.ends=np.cumsum([float(l.length) for l in self.lanes]); self.starts=np.r_[0.,self.ends[:-1]]
        self.index=0
        self.origin=self.project(position)[0]
    @classmethod
    def from_agent(cls, agent):
        nav=agent.navigation; graph=nav.map.road_network.graph
        idx=int(agent.lane.index[-1]); nodes=list(nav.checkpoints)
        lanes=[]
        for a,b in zip(nodes,nodes[1:]):
            options=graph[a][b]
            if idx>=len(options): raise ValueError('Route changes lane count; unsupported in pilot')
            lanes.append(options[idx])
        if not lanes or lanes[0].index!=agent.lane.index: raise ValueError('Unexpected initial route lane')
        return cls(lanes,agent.position)
    def project(self,pos):
        # Compare geometrical distances to finite segments, not unbounded centerlines.
        best=None
        for i in range(max(0,self.index-1),min(len(self.lanes),self.index+3)):
            lane=self.lanes[i]; s,y=map(float,lane.local_coordinates(pos)); cl=float(np.clip(s,0,lane.length))
            cost=float(np.linalg.norm(np.asarray(pos)[:2]-np.asarray(lane.position(cl,0))[:2]))
            candidate=(cost,abs(i-self.index),i,cl,y)
            if best is None or candidate[:2]<best[:2]: best=candidate
        _,_,i,s,y=best; self.index=i; lane=self.lanes[i]
        width=float(lane.width_at(s) if hasattr(lane,'width_at') else lane.width)
        return float(self.starts[i]+s),y,float(lane.heading_theta_at(s)),width,i
    def at(self,distance):
        s=self.origin+distance
        if not 0<=s<self.ends[-1]: raise ValueError('Obstacle beyond route')
        i=int(np.searchsorted(self.ends,s,side='right')); l=self.lanes[i]; local=s-self.starts[i]
        return l.position(local,0),float(l.heading_theta_at(local)),l
    @property
    def remaining(self):return float(self.ends[-1]-self.origin)


def fault_flags(scenario,k,dt=.1):
    t=k*dt
    if scenario=='repeated':
        # Integer step arithmetic avoids floating boundary ambiguity.
        phase=k%round(10/dt)
        return round(4/dt)<=phase<round(8/dt),round(5/dt)<=phase<round(9/dt)
    if scenario=='long_dropout': return 3<=t<13,3<=t<13
    return scenario in ('lane_dropout','combined') and 4<=t<8,scenario in ('range_freeze','combined') and 5<=t<9

def audit(rows,scenario,steps,outcome,dt=.1):
    expected=[fault_flags(scenario,k,dt) for k in range(steps)]
    seen=[fault_flags(scenario,k,dt) for k in range(len(rows))]
    match=all(bool(r['lane_fault'])==l and bool(r['range_fault'])==f for r,(l,f) in zip(rows,seen))
    expected_l=sum(l for l,f in expected); expected_r=sum(f for l,f in expected)
    actual_l=sum(r['lane_fault'] for r in rows); actual_r=sum(r['range_fault'] for r in rows)
    full=match and actual_l==expected_l and actual_r==expected_r
    complete=len(rows)==steps
    adverse=outcome in ('collision','departure')
    # Keep adverse outcomes, never silently discard them; only administrative truncation is invalid.
    status='complete' if complete and full else 'adverse_early' if adverse and match else 'invalid'
    return dict(protocol_status=status,complete_fault_windows=int(full),expected_lane_fault_steps=expected_l,expected_range_fault_steps=expected_r,actual_lane_fault_steps=actual_l,actual_range_fault_steps=actual_r)


def angle_delta(a,b):
    return (a-b+math.pi)%(2*math.pi)-math.pi


def turn_sections(route):
    """Detect curvature geometrically, not by map name or segment count."""
    out=[]
    for i,l in enumerate(route.lanes):
        length=float(l.length)
        # Summed heading change, robust to wrapping and long arcs.
        hs=[float(l.heading_theta_at(s)) for s in np.linspace(0,length, max(3,math.ceil(length)+1))]
        turn=sum(abs(angle_delta(b,a)) for a,b in zip(hs,hs[1:]))
        start=float(route.starts[i]-route.origin);end=float(route.ends[i]-route.origin)
        if turn>.12 and end>0:out.append((max(0.,start),end,turn))
    return out


def curved_exposure(route,previous,current):
    """Arc distance and heading variation along the portion actually traversed."""
    if current<=previous:return 0.,0.
    distance=turn=0.
    for i,l in enumerate(route.lanes):
        a=max(previous,route.starts[i]-route.origin);b=min(current,route.ends[i]-route.origin)
        if b<=a:continue
        x=a+route.origin-route.starts[i];y=b+route.origin-route.starts[i]
        delta=abs(angle_delta(float(l.heading_theta_at(y)),float(l.heading_theta_at(x))))
        if delta>1e-5:distance+=b-a;turn+=delta
    return distance,turn


def obstacle_start(route,geometry,steps,dt,seed):
    rng=np.random.default_rng(seed)
    base=max(30.,steps*dt*2.5)+rng.uniform(-1,1)
    if geometry=='curve':
        turns=turn_sections(route)
        if not turns:raise RuntimeError('No curved segment in planned route')
        start,end,turn=turns[0]
        if start>steps*dt*2.:raise RuntimeError(f'First curve too far: {start:.1f} m')
        base=max(base,end+10.)
    if base+5>=route.remaining:raise RuntimeError('Obstacle cannot be placed beyond the required curve')
    return float(base)


def benchmark_obstacle_start(route, geometry, seed, scenario):
    """Initial target center within 45 m; independent of episode duration."""
    rng = np.random.default_rng(seed)
    distance = (40.0 if scenario == 'closing_target' else 36.0) + rng.uniform(-2., 2.)
    if geometry == 'curve':
        turns = turn_sections(route)
        if not turns:
            raise RuntimeError('No curved segment in planned route')
        start, end, turn = turns[0]
        # Require enough travel before the target to encounter the first arc.
        distance = max(distance, start + 16.)
        if distance > 45.:
            raise RuntimeError(f'First curve too distant for bounded target placement: {start:.2f} m')
    if distance + 5. >= route.remaining:
        raise RuntimeError('Target exceeds planned route')
    return float(distance)
