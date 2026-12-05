import sys,unittest,math,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from route import Route,audit,fault_flags,curved_exposure,turn_sections,obstacle_start
from actuator import Actuator,fit_calibration
from metadrive_pilot import episode,front_range,META_METHODS,geometry_check,obstacle_offset,preflight_pass,config_for,calibrate

class Straight:
    def __init__(self,a,b,x,length,y=0):self.index=(a,b,0);self.x=x;self.y=y;self.length=length;self.width=3.5
    def position(self,s,y):return np.array([self.x+s,self.y+y])
    def local_coordinates(self,p):return p[0]-self.x,p[1]-self.y
    def heading_theta_at(self,s):return 0.

class Arc:
    def __init__(self,r=15,theta=math.pi/2):self.index=('b','c',0);self.r=r;self.length=r*theta;self.width=3.5
    def position(self,s,y):
        a=s/self.r;return np.array([5+(self.r-y)*math.sin(a),self.r-(self.r-y)*math.cos(a)])
    def local_coordinates(self,p):
        x,y=p[0]-5,p[1]-self.r;return math.atan2(x,-y)*self.r,self.r-math.hypot(x,y)
    def heading_theta_at(self,s):return s/self.r

class Vertical(Straight):
    def position(self,s,y):return np.array([self.x-y,self.y+s])
    def local_coordinates(self,p):return p[1]-self.y,self.x-p[0]
    def heading_theta_at(self,s):return math.pi/2

class FakeObject:
    def __init__(self,p):self.id='fake';self.position=np.asarray(p)
    def set_position(self,p):self.position=np.asarray(p)
    def set_heading_theta(self,h):self.heading=h

class FakeEnv:
    """Route-following test double, exact path, no physical dynamics or sensor validation."""
    def __init__(self,early=None,geometry='straight'):self.early=early;self.geometry=geometry;self.engine=NS(clear_objects=lambda ids:None)
    def reset(self,seed):
        lanes=[Straight('a','b',0,5),Straight('b','c',5,20),Straight('c','d',25,400)] if self.geometry=='straight' else [Straight('a','b',0,5),Arc(),Vertical('c','d',20,400,15)]
        graph={l.index[0]:{l.index[1]:[l]} for l in lanes};nav=NS(checkpoints=['a','b','c','d'],map=NS(road_network=NS(graph=graph)))
        self.agent=NS(lane=lanes[0],navigation=nav,position=np.array([1.,0.]),WIDTH=1.7,LENGTH=4.,heading_theta=0.,speed_km_h=0.);self.k=0;self.v=0.;self.s=0.;self.route=Route(lanes,self.agent.position);self.obstacle=None
        return self.obs(),{}
    def obs(self):return np.ones(240)
    def step(self,action):
        self.k+=1;u=float(action[1]);nv=max(0.,self.v+u*(2.85 if u>=0 else 12)*.1);self.s+=(self.v+nv)*.05;self.v=nv
        pos,h,l=self.route.at(self.s);self.agent.position=pos;self.agent.heading_theta=h;self.agent.lane=l;self.agent.speed_km_h=nv*3.6
        return self.obs(),0.,self.k==self.early,False,{}

def spawn(e,p,h,l,s):e.obstacle=FakeObject(p);return e.obstacle

class ProtocolTests(unittest.TestCase):
    def test_transition(self):
        r=Route([Straight('a','b',0,5),Straight('b','c',5,10),Straight('c','d',15,100)],[1,0]);self.assertAlmostEqual(r.project([4,0])[0],4);s,y,h,w,i=r.project([6,0]);self.assertEqual(i,1);self.assertAlmostEqual(s,6);self.assertEqual(r.at(20)[0][0],21)
    def test_curve_exposure(self):
        env=FakeEnv(geometry='curve');env.reset(1);r=env.route
        self.assertAlmostEqual(turn_sections(r)[0][0],4);self.assertGreater(obstacle_start(r,'curve',300,.1,42),turn_sections(r)[0][1]);d,h=curved_exposure(r,0,14);self.assertAlmostEqual(d,10);self.assertAlmostEqual(h,10/15);self.assertTrue(geometry_check('curve',d,h));self.assertFalse(geometry_check('curve',0,0))
    def test_curve_reject_straight(self):
        e=FakeEnv();e.reset(1)
        with self.assertRaises(RuntimeError):obstacle_start(e.route,'curve',300,.1,42)
    def test_fault_schedule(self):
        x=[fault_flags('combined',k) for k in range(150)];self.assertEqual(sum(l for l,r in x),40);self.assertEqual(sum(r for l,r in x),40)
    def test_early_invalid(self):
        x=[dict(lane_fault=0,range_fault=0) for i in range(19)];self.assertEqual(audit(x,'combined',150,'terminated')['protocol_status'],'invalid');self.assertEqual(audit(x,'combined',150,'collision')['protocol_status'],'adverse_early')
    def test_runner_full(self):
        for method in META_METHODS:
            r,e=episode(FakeEnv(),method,'combined',42,150,spawn);self.assertEqual(len(r),150);self.assertEqual(e['protocol_status'],'complete');self.assertEqual(e['actual_lane_fault_steps'],40);self.assertEqual(e['actual_range_fault_steps'],40);self.assertTrue(e['geometry_exposed'])
    def test_repeated_fault_schedule(self):
        flags=[fault_flags('repeated',k) for k in range(300)];self.assertEqual(sum(l for l,r in flags),120);self.assertEqual(sum(r for l,r in flags),120)
        self.assertEqual(audit([dict(lane_fault=l,range_fault=r) for l,r in flags],'repeated',300,'horizon')['protocol_status'],'complete')
    def test_long_dropout_schedule(self):
        flags=[fault_flags('long_dropout',k) for k in range(300)];self.assertEqual(sum(l for l,r in flags),100);self.assertEqual(sum(r for l,r in flags),100)
    def test_extended_runner(self):
        r,e=episode(FakeEnv(),'pact','repeated',42,300,spawn);self.assertEqual(len(r),300);self.assertEqual(e['protocol_status'],'complete');self.assertEqual(e['actual_lane_fault_steps'],120);self.assertEqual(e['actual_range_fault_steps'],120)
    def test_curve_dynamic_runner(self):
        r,e=episode(FakeEnv(geometry='curve'),'pact','dynamic',42,300,spawn,geometry='curve');self.assertEqual(e['protocol_status'],'complete');self.assertGreater(e['curve_distance_m'],4);self.assertGreater(e['curve_turn_rad'],.12);self.assertAlmostEqual(e['obstacle_motion_m'],3.2);self.assertEqual(e['inconsistent_steps'],0)
    def test_runner_early(self):
        r,e=episode(FakeEnv(20),'pact','combined',42,150,spawn);self.assertEqual(len(r),19);self.assertEqual(e['protocol_status'],'invalid');self.assertEqual(e['fault_steps'],0);self.assertFalse(preflight_pass(e,r,'straight','combined'))
    def test_brake_hold(self):
        a=Actuator();self.assertGreater(a.command(1.6,2,2.16),0);self.assertLess(a.command(-2.5,2,1.75),0);self.assertEqual(a.command(-2.5,0,0),-1);self.assertEqual(a.command(0,.01,0),-1)
    def test_lidar(self):
        a=np.ones(240);a[0]=.2;self.assertAlmostEqual(front_range(a,2),8)
    def test_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            c=calibrate(FakeEnv(),Path(d),42);self.assertTrue(c['passed']);self.assertAlmostEqual(c['accel_gain'],2.85);self.assertAlmostEqual(c['brake_gain'],12);self.assertEqual(c['max_hold_speed'],0)
    def test_moving_bound(self):
        x=[obstacle_offset('dynamic',i*.1) for i in range(300)];self.assertAlmostEqual(min(x),-3.2);self.assertLessEqual(max(abs(a-b) for a,b in zip(x,x[1:])),.040001)
    def test_preflight_gate(self):
        e=dict(protocol_status='complete',geometry_exposed=1,moving_fault_steps=30,collision=0,departure=0,inconsistent_steps=0,moving_infeasible_steps=0,obstacle_motion_m=3.2)
        self.assertTrue(preflight_pass(e,[],'curve','dynamic'))
        for k,v in [('geometry_exposed',0),('moving_infeasible_steps',1),('obstacle_motion_m',0),('moving_fault_steps',0),('collision',1)]:self.assertFalse(preflight_pass({**e,k:v},[],'curve','dynamic'))
    def test_map_config(self):
        cfg=config_for('curve',300,42,1);self.assertEqual(cfg['map'],3);self.assertEqual(cfg['map_config']['type'],'block_sequence');self.assertTrue(cfg['map_config']['config'].startswith('C'));self.assertFalse(config_for('straight',300,42,1)['vehicle_config']['enable_reverse'])
if __name__=='__main__':unittest.main()
