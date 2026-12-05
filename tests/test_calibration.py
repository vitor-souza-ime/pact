import unittest,tempfile,json,csv,contextlib,io
from pathlib import Path
from test_protocol import FakeEnv
from actuator import Actuator,BrakeHold,HOLD_CANDIDATES
from metadrive_pilot import calibrate,config_for,episode
from test_protocol import spawn

class OscillatingBrakeEnv(FakeEnv):
    """Test double only: high brake near zero produces residual wheel-speed oscillation."""
    def __init__(self,limit=.12):super().__init__();self.limit=limit
    def step(self,action):
        before=self.v;obs,r,term,trunc,info=super().step(action)
        if action[1]<-self.limit and before<.35:
            self.v=.21;self.agent.speed_km_h=self.v*3.6
        return obs,r,term,trunc,info

class CalibrationTests(unittest.TestCase):
    def test_hysteresis_and_release(self):
        h=BrakeHold(.15);self.assertIsNone(h.command(.5,True));self.assertEqual(h.command(.3,True),-.15);self.assertEqual(h.command(.4,True),-.15);self.assertIsNone(h.command(.5,True));self.assertIsNone(h.command(.1,False))
    def test_emergency_hold_and_release(self):
        a=Actuator(hold_brake=.08);self.assertEqual(a.command(-2.5,2,0,True),-1);self.assertEqual(a.command(-2.5,.21,0,True),-.08);self.assertGreater(a.command(1.5,0,.15),0)
    def test_sweep_recovers_from_jitter(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            c=calibrate(OscillatingBrakeEnv(),Path(d)/'nested',42);self.assertTrue(c['passed']);self.assertEqual(c['hold_brake'],.08);self.assertFalse(c['attempts'][0]['passed']);self.assertIn('hold_speed',c['attempts'][0]['failed_checks']);self.assertLess(c['max_hold_speed'],.15)
            with (Path(d)/'nested/calibration_steps.csv').open() as f:rows=list(csv.DictReader(f));self.assertEqual(len(rows),780)
            self.assertEqual(json.loads((Path(d)/'nested/calibration.json').read_text())['schema'],2)
    def test_all_fail_retains_diagnostics(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            c=calibrate(OscillatingBrakeEnv(limit=0),Path(d),42);self.assertFalse(c['passed']);self.assertEqual(len(c['attempts']),len(HOLD_CANDIDATES));self.assertTrue((Path(d)/'calibration_steps.csv').exists())
    def test_early_exit_retains_diagnostics(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            c=calibrate(FakeEnv(early=20),Path(d),42);self.assertFalse(c['passed']);self.assertEqual(len(c['attempts']),1);self.assertIn('terminated early',c['attempts'][0]['error']);self.assertTrue((Path(d)/'calibration_steps.csv').exists())
    def test_decision_rate_constant(self):
        for dt in (.02,.01,.005):
            c=config_for('straight',300,42,1,physics_step=dt);self.assertAlmostEqual(c['physics_world_step_size']*c['decision_repeat'],.1)
    def test_calibrated_episode(self):
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            c=calibrate(FakeEnv(),Path(d),42);r,e=episode(FakeEnv(),'pact','repeated',42,300,spawn,calibration=c);self.assertEqual(e['protocol_status'],'complete');self.assertEqual(e['moving_infeasible_steps'],0)
if __name__=='__main__':unittest.main()
