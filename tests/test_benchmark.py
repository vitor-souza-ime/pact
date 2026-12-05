import unittest,sys,tempfile,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_protocol import FakeEnv,spawn
from metadrive_pilot import episode,preflight_pass,obstacle_offset,META_METHODS,META_SCENARIOS
from route import benchmark_obstacle_start
from run_experiments import jobs

class BenchmarkTests(unittest.TestCase):
    def test_bounded_placement(self):
        for g in ('straight','curve'):
            env=FakeEnv(geometry=g);env.reset(42)
            for seed in range(3200,3230):
                self.assertLessEqual(benchmark_obstacle_start(env.route,g,seed,'closing_target'),45)
    def test_preflight_close_targets(self):
        for g in ('straight','curve'):
            for sc in ('repeated','dynamic','closing_target'):
                r,e=episode(FakeEnv(geometry=g),'pact',sc,42,300,spawn,geometry=g,benchmark=True)
                self.assertTrue(preflight_pass(e,r,g,sc),(g,sc,e))
                self.assertLessEqual(e['obstacle_route_distance_m'],45)
    def test_target_motion_bound(self):
        x=[obstacle_offset('closing_target',k*.1) for k in range(600)]
        self.assertAlmostEqual(min(x),-8)
        self.assertLessEqual(max(abs(a-b) for a,b in zip(x,x[1:])),.0500001)
    def test_speed_caps(self):
        for vmax in (2.5,3.,3.5,4.):
            r,e=episode(FakeEnv(),'pact','combined',3200,600,spawn,vmax=vmax,benchmark=True)
            self.assertEqual(e['vmax_mps'],vmax)
            self.assertEqual(e['protocol_status'],'complete')
            self.assertLessEqual(max(x['target_mps'] for x in r),vmax+.25)
            self.assertTrue(math.isfinite(e['moving_jerk_rms']))
    def test_matrix(self):
        self.assertEqual(len(list(jobs())),8)
        self.assertEqual(len(META_METHODS)*len(META_SCENARIOS)*30*2+2*4*30*2*3,5760)

if __name__=='__main__':unittest.main()
