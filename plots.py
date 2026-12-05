"""Generate pilot plots from CSVs, without manual edits."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pact import METHODS

def read(p):
    with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def generate(out):
    out=Path(out);rows=read(out/'steps.csv');summary=read(out/'summary.csv')
    seed=min(int(r['seed']) for r in rows)
    fig,ax=plt.subplots(3,1,figsize=(9,8),sharex=True,constrained_layout=True)
    for m in METHODS:
        rr=[r for r in rows if r['scenario']=='combined' and int(r['seed'])==seed and r['method']==m]
        t=[float(r['t_s']) for r in rr]; ax[0].plot(t,[float(r['speed_mps']) for r in rr],label=m);ax[1].plot(t,[float(r['true_gap_m']) for r in rr],label=m);ax[2].plot(t,[float(r['x_m']) for r in rr],label=m)
    for a in ax:
        a.axvspan(4,9,alpha=.10,color='gray',label='fault window');a.grid(alpha=.2)
    ax[0].set_ylabel('Speed (m/s)');ax[1].set_ylabel('True clearance (m)');ax[2].set_ylabel('Progress (m)');ax[2].set_xlabel('Simulation time (s)');ax[0].legend(ncol=2);fig.suptitle('Combined fault | synthetic pilot | seed '+str(seed));fig.savefig(out/'combined_trace.png',dpi=170);plt.close(fig)
    rr=[r for r in rows if r['scenario']=='combined' and int(r['seed'])==seed and r['method']=='pact'];t=[float(r['t_s']) for r in rr]
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True);ax[0].plot(t,[float(r['lane_age_s']) for r in rr],label='Lane age');ax[0].plot(t,[float(r['range_age_s']) for r in rr],label='Range age');ax[0].legend();ax[0].set_ylabel('Age (s)');ax[1].plot(t,[float(r['target_mps']) for r in rr],label='PACT speed limit');ax[1].plot(t,[float(r['speed_mps']) for r in rr],label='Actual speed');ax[1].legend();ax[1].set_ylabel('Speed (m/s)');ax[1].set_xlabel('Simulation time (s)');fig.suptitle('PACT response to observation staleness');fig.savefig(out/'pact_response.png',dpi=170);plt.close(fig)
    allr=[r for r in summary if r['scenario']=='all'];fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True);ax.bar([r['method'] for r in allr],[float(r['mean_stop_fault_s']) for r in allr]);ax.set_ylabel('Stopped during fault (s/episode)');ax.set_title('Availability proxy | synthetic pilot');fig.savefig(out/'availability.png',dpi=170);plt.close(fig)
if __name__=='__main__':
    import sys
    generate(sys.argv[1] if len(sys.argv)>1 else 'results/pilot')
