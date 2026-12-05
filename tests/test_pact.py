import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pact import Governor, Params, Sample
from baseline import decide, stop_distance
from pilot import simulate
class PactTests(unittest.TestCase):
    def test_no_initial(self): self.assertEqual(Governor('pact').decide(0,0,0,0,None,None).target,0)
    def test_fresh_nominal(self): self.assertGreater(Governor('pact').decide(0,0,0,0,Sample(0,0,0,0),Sample(25,0,0,0)).target,0)
    def test_staleness_monotonic(self):
        l=Sample(0,0,0,0); f=Sample(8,0,0,0)
        s=[Governor('pact').decide(t,0,0,1,l,f).range_lower for t in range(15)]
        self.assertTrue(all(x>=y-1e-9 for x,y in zip(s,s[1:])))
    def test_odometry_reduces_clearance(self):
        l=Sample(0,0,0,0); f=Sample(10,0,0,0)
        self.assertLess(Governor('pact').decide(1,4,0,0,l,f).range_lower,Governor('pact').decide(1,0,0,0,l,f).range_lower)
    def test_lateral_margin(self): self.assertEqual(Governor('pact').decide(0,0,0,0,Sample(.8,0,0,0),Sample(25,0,0,0)).target,0)
    def test_baseline_timeout(self): self.assertEqual(decide('fixed_timeout',1,0,0,0,Sample(0,0,0,0),Sample(25,0,0,0)).target,0)
    def test_current_infeasible(self): self.assertFalse(Governor('pact').decide(0,0,0,4,Sample(0,0,0,0),Sample(1,0,0,0)).current_stop_feasible)
    def test_future_timestamp(self):
        with self.assertRaises(ValueError): Governor('pact').decide(0,0,0,0,Sample(0,1,0,0),Sample(3,0,0,0))
    def test_reproducibility(self):
        a,b=simulate('pact','combined',42); c,d=simulate('pact','combined',42)
        self.assertEqual([r['speed_mps'] for r in a],[r['speed_mps'] for r in c]); self.assertEqual(b['collision'],d['collision'])
