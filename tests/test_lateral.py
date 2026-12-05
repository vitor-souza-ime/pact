"""Geometry-sign regression and independent kinematic bicycle test double.
Not a replacement for MetaDrive's Bullet vehicle dynamics.
"""
import math,unittest
from types import SimpleNamespace as NS
import numpy as np
from test_protocol import Straight,Arc,Vertical,FakeEnv,spawn
from route import Route
from lateral import lateral_command,left_sign,DRIFT_PER_SPEED
from metadrive_pilot import episode,preflight_pass,preflight_checks

class LaneConvention:
    def __init__(self,lane,side=1,mirror=1):
        self.base=lane;self.side=side;self.mirror=mirror
        self.length=lane.length;self.width=lane.width;self.index=lane.index
    def position(self,s,y):return np.asarray(self.base.position(s,self.side*y))*[1,self.mirror]
    def local_coordinates(self,p):
        s,y=self.base.local_coordinates(np.asarray(p)[:2]*[1,self.mirror]);return s,self.side*y
    def heading_theta_at(self,s):return self.mirror*self.base.heading_theta_at(s)

class BicycleEnv(FakeEnv):
    def __init__(self,geometry='curve',side=-1,mirror=1,gain=.26):
        super().__init__(geometry=geometry);self.side=side;self.mirror=mirror;self.gain=gain
    def reset(self,seed):
        super().reset(seed)
        # The double uses a 55 m radius similar to the observed preflight curve.
        if self.geometry=='curve':
            r=55.;a=math.pi/2
            raw=[Straight('a','b',0,5),Arc(r,a),Vertical('c','d',5+r,400,r)]
        else:raw=list(self.route.lanes)
        # Mirroring flips the native sign; preserve the requested world convention.
        lanes=[LaneConvention(l,self.side*self.mirror,self.mirror) for l in raw]
        graph={l.index[0]:{l.index[1]:[l]} for l in lanes}
        self.agent.navigation=NS(checkpoints=['a','b','c','d'],map=NS(road_network=NS(graph=graph)))
        self.agent.lane=lanes[0];self.route=Route(lanes,self.agent.position);self.agent.WIDTH=1.852
        return self.obs(),{}
    def step(self,action):
        self.k+=1;steer,u=map(float,action);nv=max(0.,self.v+u*(2.8698 if u>=0 else 12.7057)*.1)
        dx=(self.v+nv)*.05;h=self.agent.heading_theta;dh=self.gain*steer*dx
        self.agent.position=self.agent.position+dx*np.array([math.cos(h+dh/2),math.sin(h+dh/2)])
        self.agent.heading_theta=h+dh;self.v=nv;self.agent.speed_km_h=nv*3.6
        _,_,_,_,i=self.route.project(self.agent.position);self.agent.lane=self.route.lanes[i]
        return self.obs(),0.,False,False,{}

class LateralTests(unittest.TestCase):
    def test_coordinate_conventions(self):
        for side in (-1,1):
            lane=LaneConvention(Straight('a','b',0,100),side)
            route=Route([lane],[1,0]);self.assertEqual(left_sign(route,2),side)
            self.assertLess(lateral_command(route,2,0,.3*side,2),0)
            self.assertGreater(lateral_command(route,2,0,-.3*side,2),0)
    def test_centerline(self):
        route=Route([Straight('a','b',0,100)],[1,0]);self.assertEqual(lateral_command(route,2,0,0,2),0)
    def test_mirrored_curves(self):
        for mirror in (-1,1):
            env=BicycleEnv(mirror=mirror);env.reset(42);r=env.route
            pos,h,_=r.at(10);self.assertGreater(mirror*lateral_command(r,10,h,0,3),0)
    def test_preflight_checks(self):
        e=dict(protocol_status='complete',geometry_exposed=1,moving_fault_steps=30,collision=0,departure=0,inconsistent_steps=0,moving_infeasible_steps=1,obstacle_motion_m=3.2)
        checks=preflight_checks(e,'curve','dynamic');self.assertEqual([k for k,v in checks.items() if not v],['moving_feasible'])
    def test_bicycle_preflight(self):
        c=dict(accel_gain=2.8698,brake_gain=12.7057,kp=.4,assumed_brake=2.5,hold_brake=.15)
        for g in ('straight','curve'):
            for mirror in (-1,1):
                for sc in ('repeated','dynamic'):
                    r,e=episode(BicycleEnv(g,mirror=mirror),'pact',sc,42,300,spawn,geometry=g,calibration=c)
                    self.assertTrue(preflight_pass(e,r,g,sc),(g,mirror,sc,e))
                    self.assertLess(max(abs(x['lateral_offset_m']) for x in r),.25)
