"""Exercise the actual benchmark CLI with an explicitly labeled test double."""
import sys,types,tempfile,contextlib,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'tests'))
from test_protocol import FakeEnv,spawn
from metadrive_pilot import main,calibrate
from run_experiments import jobs
from paper_analysis import aggregate
from analyze_metadrive import analyze

class Adapter(FakeEnv):
    def __init__(self,cfg):
        super().__init__(geometry='curve' if cfg['map_config']['config'].startswith('C') else 'straight')
        self.engine.spawn_object=lambda cls,position,heading_theta,lane,static,random_seed:spawn(self,position,heading_theta,lane,random_seed)
    def close(self):pass


def verify():
    for name in ('metadrive','metadrive.envs','metadrive.envs.metadrive_env','metadrive.component','metadrive.component.static_object','metadrive.component.static_object.traffic_object'):
        sys.modules[name]=types.ModuleType(name)
    sys.modules['metadrive.envs.metadrive_env'].MetaDriveEnv=Adapter
    sys.modules['metadrive.component.static_object.traffic_object'].TrafficWarning=object
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);c=calibrate(FakeEnv(),root/'calibration',42);cal=root/'calibration/calibration.json';assert c['passed']
        for out,args in jobs(2,3200,600,'mock'):
            out=root/Path(out).name
            args[args.index('--calibration')+1]=str(cal)
            args=[x for x in args if x!='--capture']
            sys.argv=['metadrive_pilot.py',*args,'--out',str(out)]
            with contextlib.redirect_stdout(io.StringIO()):main()
            analyze(out)
            if out.name=='main_straight':
                with contextlib.redirect_stdout(io.StringIO()) as log:main()
                assert log.getvalue().count('Resumed ')==144
            assert not (out/'steps.csv').exists()
        aggregate(root,2)
        import csv
        with (root/'main_episodes.csv').open() as f:main_rows=list(csv.DictReader(f))
        with (root/'speed_sweep_episodes.csv').open() as f:sweep_rows=list(csv.DictReader(f))
        assert len(main_rows)==288 and len(sweep_rows)==128
        assert all(float(r['obstacle_route_distance_m'])<=45 for r in main_rows)
        print(f'TEST DOUBLE ONLY: {len(main_rows)} main + {len(sweep_rows)-32} sweep episodes; compressed logs, resume, paired analysis, figures verified.')
if __name__=='__main__':verify()
