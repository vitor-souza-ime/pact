"""Independent kinematic steering regression, not MetaDrive evidence."""
import itertools,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'tests'))
from test_lateral import BicycleEnv
from test_protocol import spawn
from metadrive_pilot import episode,preflight_pass
from pilot import write_csv

def main():
    c=dict(accel_gain=2.8698,brake_gain=12.7057,kp=.4,assumed_brake=2.5,hold_brake=.15)
    results=[]
    for g,mirror,gain,sc,seed in itertools.product(('straight','curve'),(-1,1),(.18,.26,.34),('repeated','dynamic'),(42,1700,1701,1702)):
        rows,e=episode(BicycleEnv(g,mirror=mirror,gain=gain),'pact',sc,seed,300,spawn,geometry=g,calibration=c)
        results.append(dict(geometry=g,mirror=mirror,steer_gain=gain,passed=preflight_pass(e,rows,g,sc),max_abs_offset=max(abs(r['lateral_offset_m']) for r in rows),**e))
    out=Path('results/local/lateral_mock');out.mkdir(parents=True,exist_ok=True);write_csv(out/'episodes.csv',results)
    print(f'BICYCLE MOCK ONLY: {sum(e["passed"] for e in results)}/{len(results)} pass; {sum(e["steps"] for e in results)} steps; max absolute offset {max(e["max_abs_offset"] for e in results):.6f} m')
    assert all(e['passed'] for e in results)
if __name__=='__main__':main()
