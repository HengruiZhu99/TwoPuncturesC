"""Plot stored export-continuity evidence; does not load or change a solution."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,default=Path(__file__).parent);args=ap.parse_args();root=args.evidence
r=json.loads((root/'wide01/report.json').read_text());rows=r['crossing_observer']['steps'];steps=np.array([a['step'] for a in rows])
fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
colors=dict(hard='#b63636',core='#bc851e',shell='#4278a9',blend='#21875d')
labels=dict(hard='Hard switch at r = 0.46',core='Explicit core',shell='Explicit shell',blend='C6 total-field blend')
for ax,key,title in zip(axes,['H_linf','M_norm_linf'],[r'$\max|H|$',r'$\max\sqrt{\gamma^{ij}M_i M_j}$']):
    for kind in colors:
        ax.loglog(steps,[a[kind][key] for a in rows],'-o',color=colors[kind],label=labels[kind],lw=1.8,ms=4)
    ax.invert_xaxis();ax.grid(True,which='both',alpha=.2);ax.set_xlabel('Cartesian observer spacing h');ax.set_title(title+' (unscaled physical units)')
axes[0].legend(fontsize=8,loc='upper right');fig.suptitle('Finite-difference stencils crossing the export switch',fontsize=13)
fig.get_layout_engine().set(rect=(0,.06,1,.96))
fig.text(.5,.015,'Same saved N40 × N52, |m| ≤ 4 state. C6 blend changes the represented field; this is an observer-step test, not resolution convergence.',ha='center',fontsize=8)
for ext in ('png','pdf'):fig.savefig(root/('export-switch-observer.'+ext),dpi=170)
