import math,random,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pact import Governor,Params,Sample,METHODS
from pilot import simulate

class GovernorTests(unittest.TestCase):
    def test_initial_missing(self):
        g=Governor('pact');d=g.decide(0,0,0,2,None,None);self.assertEqual(d.target,0);self.assertEqual(d.reason,'missing_initial')
    def test_future_and_out_of_order(self):
        g=Governor('pact');l=Sample(0,0,0,0);f=Sample(20,0,0,0)
        with self.assertRaises(ValueError):g.decide(-1,0,0,0,l,f)
        g.decide(0,0,0,0,l,f);g.decide(1,1,0,1,l,f)
        with self.assertRaises(ValueError):g.decide(.5,1,0,1,l,f)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):Governor('pact').decide(0,0,0,0,Sample(math.nan,0,0,0),Sample(20,0,0,0))
    def test_conflicting_sample_latches(self):
        g=Governor('pact');g.decide(0,0,0,0,Sample(0,0,0,0),Sample(20,0,0,0))
        d=g.decide(.1,0,0,0,Sample(0,.1,0,0),Sample(1,.1,0,0));self.assertTrue(d.inconsistent);self.assertEqual(d.reason,'inconsistent')
        self.assertTrue(g.decide(.2,0,0,0,Sample(0,.2,0,0),Sample(20,.2,0,0)).inconsistent)
    def test_no_expiry_discontinuity(self):
        p=Params();g=Governor('pact');l=Sample(.04,0,0,0);f=Sample(20,0,0,0)
        g.bounds(0,0,0,l,f,p);l2=Sample(-.04,.1,0,0);g.bounds(.1,0,0,l2,f,p)
        before=g.bounds(8.,0,0,l2,f,p)[1];after=g.bounds(8.1,0,0,l2,f,p)[1]
        self.assertAlmostEqual(before-after,.1*p.lane_growth,places=9)
    def test_recursive_contains_truth(self):
        rng=random.Random(111);p=Params();g=Governor('pact');x=0.;y=0.;obs=30.;l=f=None
        for k in range(1000):
            t=k*.1;x+=rng.uniform(0,.3);y+=rng.uniform(-.01,.01);obs+=rng.uniform(-.06,.06);s=x*1.005
            if k==0 or rng.random()<.2:l=Sample(y+rng.uniform(-p.lane_error,p.lane_error),t,s,y)
            if k==0 or rng.random()<.2:f=Sample(obs-x+rng.uniform(-p.range_error,p.range_error),t,s,y)
            g.bounds(t,s,y,l,f,p);*_,rl,ru,el,eu=g.state
            self.assertLessEqual(rl,obs-x+1e-8);self.assertGreaterEqual(ru,obs-x-1e-8)
            self.assertLessEqual(el,y+1e-8);self.assertGreaterEqual(eu,y-1e-8);self.assertFalse(g.inconsistent)
    def test_random_successors_20000(self):
        rng=random.Random(1337);p=Params();n=0
        for i in range(20000):
            v=rng.uniform(0,p.vmax);r=rng.uniform(0,35);e=rng.uniform(-.85,.85);age=rng.uniform(0,7);x=rng.uniform(0,10)
            g=Governor('pact');d=g.decide(age,x,0,v,Sample(e,0,0,0),Sample(r,0,0,0),p)
            self.assertGreaterEqual(d.acceleration,-p.brake-1e-8);self.assertLessEqual(d.acceleration,1.6+1e-8)
            self.assertGreaterEqual(d.target,0.);self.assertLessEqual(d.target,p.vmax+1e-8)
            if d.reason in ('limited','nominal'):
                n+=1;self.assertGreaterEqual(d.next_margin_long-p.approach_bound*g.dwell,-1e-8);self.assertGreaterEqual(d.next_margin_lat,-1e-8)
        self.assertGreater(n,1000)
    def test_regression_long_dropout(self):
        _,e=simulate('pact','long_dropout',204);self.assertEqual(e['moving_infeasible_steps'],0)
    def test_regression_dynamic(self):
        for s in (100,101,103,109):self.assertEqual(simulate('pact','dynamic',s)[1]['collision'],0)
    def test_latest_only(self):
        for m in METHODS:
            r,e=simulate(m,'combined',42,memory=False);self.assertTrue(r);self.assertGreaterEqual(e['steps'],1)
    def test_common_monitor(self):
        p=Params();ds=[Governor(m).decide(0,0,0,2,Sample(.1,0,0,0),Sample(10,0,0,0),p) for m in METHODS]
        self.assertTrue(all(d.margin_long==ds[0].margin_long and d.margin_lat==ds[0].margin_lat for d in ds))
    def test_impossible_terminal(self):
        d=Governor('pact').decide(0,0,0,3.,Sample(0,0,0,0),Sample(.1,0,0,0));self.assertFalse(d.hard_feasible);self.assertAlmostEqual(d.acceleration,-2.5)
if __name__=='__main__':unittest.main()
