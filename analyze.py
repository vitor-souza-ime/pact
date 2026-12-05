"""Paired seed-cluster bootstrap; descriptive within this synthetic test distribution."""
import argparse,csv
from pathlib import Path
import numpy as np
from pilot import write_csv

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/stress');a=ap.parse_args();out=Path(a.out)
    with (out/'episodes.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    index={(r['method'],r['scenario'],r['seed']):r for r in rows}
    keys=sorted({(r['scenario'],r['seed']) for r in rows});seeds=sorted({k[1] for k in keys});rng=np.random.default_rng(12345);n=10000
    boot=rng.integers(0,len(seeds),size=(n,len(seeds)));summary=[]
    for method in sorted({r['method'] for r in rows}-{'pact'}):
        for metric in ('collision','moving_infeasible_steps','min_gap_m','progress_m','stop_during_fault_s','jerk_rms'):
            ds=np.array([np.mean([float(index['pact',sc,seed][metric])-float(index[method,sc,seed][metric]) for sc,s in keys if s==seed]) for seed in seeds]);ci=np.percentile(ds[boot].mean(axis=1),[2.5,97.5])
            summary.append(dict(reference=method,metric=metric,paired_difference_pact_minus_reference=ds.mean(),bootstrap95_lo=ci[0],bootstrap95_hi=ci[1],seed_clusters=len(seeds),bootstrap_samples=n))
    write_csv(out/'paired_bootstrap.csv',summary)
if __name__=='__main__':main()
