"""Reproducible experiment entry point. No installation or environment changes."""
import argparse, hashlib, json, subprocess, sys, zipfile, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parent
FILES = tuple(sorted(p.name for p in ROOT.glob('*.py')))
SEED_START = 3200
N_SEEDS = 30
STEPS = 600
SPEEDS = (2.5, 3.0, 3.5)


def fingerprint():
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode()); h.update((ROOT / name).read_bytes())
    h.update(sys.version.encode()); h.update(sys.executable.encode())
    try:
        from importlib.metadata import version
        for dependency in ('metadrive-simulator', 'numpy', 'gymnasium', 'matplotlib'):
            h.update(version(dependency).encode())
    except Exception:
        pass
    return h.hexdigest()


def diagnostics():
    dest = ROOT / 'PACT_diagnostics.zip'; results = ROOT / 'results'
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob('*'):
            if p.is_file() and (p.name in ('run.log', 'config.json', 'preflight.json', 'calibration.json') or any(x.startswith(('calibration', 'preflight')) for x in p.relative_to(results).parts)):
                z.write(p, p.relative_to(ROOT))
        # Retain invalid cases and the latest completed case in each active batch.
        for folder in results.rglob('cases'):
            reports = sorted(folder.glob('*.json'), key=lambda p: p.stat().st_mtime)
            selected = {p for p in reports if load(p).get('protocol_status') == 'invalid'}
            if reports:
                selected.add(reports[-1])
            for report in selected:
                for candidate in (report, report.with_suffix('.csv'), report.with_suffix('.csv.gz')):
                    if candidate.is_file() and str(candidate.relative_to(ROOT)) not in z.namelist():
                        z.write(candidate, candidate.relative_to(ROOT))
    print(f'Diagnostic archive: {dest}', flush=True)
    return dest


def run(args, log):
    with log.open('a', encoding='utf-8') as f:
        cmd = [sys.executable, '-u', *args]
        print(' '.join(cmd), flush=True); f.write('\n' + ' '.join(cmd) + '\n')
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as p:
            for line in p.stdout:
                print(line, end='', flush=True); f.write(line); f.flush()
            if p.wait():
                raise RuntimeError('Subprocess failed; completed cases remain available for resume.')


def load(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def jobs(n=N_SEEDS, seed=SEED_START, steps=STEPS, output='paper'):
    for geometry in ('straight', 'curve'):
        args = ['--benchmark', '--compact', '--map', geometry, '--seed', str(seed), '--seeds', str(n), '--steps', str(steps), '--calibration', 'results/calibration/calibration.json']
        yield f'results/{output}/main_{geometry}', args + ['--capture']
        for speed in SPEEDS:
            yield f'results/{output}/sweep_{geometry}_{speed:g}', args + ['--sweep', '--vmax', str(speed)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='Separate two-seed infrastructure check; not paper evidence')
    ap.add_argument('--extended', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    results = ROOT / 'results'; results.mkdir(exist_ok=True)
    log = results / 'run.log'; stamp = results / 'preflight_approved.json'; fp = fingerprint()
    print(f'Results directory: {results}', flush=True)
    try:
        cal = 'results/calibration/calibration.json'; c = ROOT / cal
        old = load(c)
        if not (old.get('passed') and old.get('schema') == 2 and old.get('runner_fingerprint') == fp):
            stamp.unlink(missing_ok=True)
            run(['metadrive_pilot.py', '--calibrate', '--seed', '42', '--out', 'results/calibration'], log)
            current = load(c)
            if not current.get('passed'):
                raise RuntimeError('Calibration failed or report missing')
            current['runner_fingerprint'] = fp
            c.write_text(json.dumps(current, indent=2), encoding='utf-8')
        expected = dict(fingerprint=fp, calibration_sha256=hashlib.sha256(c.read_bytes()).hexdigest(), passed=True)
        if load(stamp) != expected or any(not load(results / f'preflight_{g}' / 'preflight.json').get('passed') for g in ('straight','curve')):
            stamp.unlink(missing_ok=True)
            for g in ('straight','curve'):
                run(['metadrive_pilot.py','--preflight','--benchmark','--map',g,'--seed','42','--steps','300','--calibration',cal,'--capture','--out',f'results/preflight_{g}'], log)
            stamp.write_text(json.dumps(expected, indent=2), encoding='utf-8')
        else:
            print('Preflight already approved for this code and calibration.', flush=True)
        print('PREFLIGHT PASS (straight and curve)', flush=True)
        if a.preflight_only:
            return
        output = 'smoke' if a.smoke else 'paper'
        for out, args in jobs(2 if a.smoke else N_SEEDS, 3100 if a.smoke else SEED_START, 300 if a.smoke else STEPS, output):
            run(['metadrive_pilot.py', *args, '--out', out], log)
            run(['analyze_metadrive.py', '--out', out], log)
        run(['paper_analysis.py', '--out', f'results/{output}', '--seeds', str(2 if a.smoke else N_SEEDS)], log)
        print(f'Complete. Archive results/{output}, results/calibration and results/preflight_* for analysis.', flush=True)
    except Exception:
        message = traceback.format_exc(); print(message, flush=True)
        with log.open('a', encoding='utf-8') as f:
            f.write(message)
        diagnostics(); raise SystemExit(1)


if __name__ == '__main__':
    main()
