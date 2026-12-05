"""Reproduce the adapter matrix using a test double; NOT MetaDrive."""
import itertools,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'tests'))
from test_protocol import FakeEnv,spawn
from metadrive_pilot import episode,META_METHODS,META_SCENARIOS,preflight_pass,calibrate
from pilot import write_csv

def main():
    out=Path('results/local/adapter_mock');out.mkdir(parents=True,exist_ok=True);results=[];check=[]
    with tempfile.TemporaryDirectory() as d: c=calibrate(FakeEnv(),Path(d),42)
    assert c['passed']
    for g,m,sc,seed in itertools.product(('straight','curve'),META_METHODS,META_SCENARIOS,[2200,2201]):
        r,e=episode(FakeEnv(geometry=g),m,sc,seed,300,spawn,geometry=g,calibration=c);results.append(dict(geometry=g,**e));assert e['protocol_status']=='complete'
    for g,sc in itertools.product(('straight','curve'),('repeated','dynamic')):
        r,e=episode(FakeEnv(geometry=g),'pact',sc,42,300,spawn,geometry=g,calibration=c);check.append(dict(geometry=g,passed=preflight_pass(e,r,g,sc),**e))
    write_csv(out/'episodes.csv',results);write_csv(out/'preflight.csv',check)
    assert all(e['passed'] for e in check);assert all(e['geometry_exposed'] for e in results)
    print('MOCK ONLY:',len(results),'episodes',sum(e['steps'] for e in results),'steps; four preflights passed')
if __name__=='__main__':main()
