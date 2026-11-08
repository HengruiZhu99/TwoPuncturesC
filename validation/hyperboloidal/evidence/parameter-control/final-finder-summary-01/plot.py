"""Accepted coordinate-spin-derived horizon targets and measured sensitivity."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent;base=out.parent
paths=[base/p for p in ('fine-baseline-l32-n40-accepted/horizons.json',
 'calibration-01/evaluation-01/horizons/horizons.json',
 'calibration-01/evaluation-02/horizons/horizons.json')]
reports=[json.loads(p.read_text()) for p in paths]
qualification=json.loads((base/'final-horizon-qualification.json').read_text())
mass=[];spin=[]
for r in reports:
 hs=sorted(r['horizons'],key=lambda h:h['hole_index']);assert len(hs)==2 and all(h['found'] for h in hs)
 m=np.array([h['mass'] for h in hs]);s=np.array([h['spin'] for h in hs])/m[:,None]**2
 mass.append(abs(m/(1/6)-1));spin.append(np.max(abs(s-np.array([0,0,.7])),axis=1))
mass,spin=np.array(mass),np.array(spin)
fig,axes=plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained')
for ax,values,label,sensitivity in zip(axes,(mass,spin),
    (r'$|M_H/(1/6)-1|$',r'$\max_i |\chi_i-\chi_{i,\mathrm{target}}|$'),
    (qualification['grid_mass_relative_linf'],qualification['grid_spin_vector_linf'])):
 for hole,color,marker,style in ((0,'#2166ac','o','-'),(1,'#b35806','s','--')):
  ax.semilogy(np.arange(3),values[:,hole],color=color,marker=marker,ls=style,
              markerfacecolor='none' if hole else color,ms=6,lw=1.4,label=f'Hole {hole}')
 ax.axhline(1e-5,color='.2',ls='--',lw=1,label='Control tolerance')
 ax.axhline(sensitivity,color='.45',ls=':',lw=1.2,label='Final fine–middle difference')
 ax.set(xlabel='Accepted correction',ylabel=label,xticks=[0,1,2],ylim=(7e-8,.04),xlim=(-.1,2.1))
 ax.grid(True,which='major',alpha=.25,lw=.4)
axes[0].set_title('Native Christodoulou mass')
axes[1].set_title('Coordinate-rotation spin')
axes[0].legend(frameon=False,fontsize=8,loc='upper right')
fig.savefig(out/'horizon-parameter-control.png',dpi=180)
fig.savefig(out/'horizon-parameter-control.pdf')
receipt=dict(sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
 figure_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('horizon-parameter-control.*')},
 description='Both holes independently measured; their curves nearly coincide naturally. Initial point0 plus two accepted seed corrections. Dotted lines are matched finite-grid sensitivities, not rigorous error bounds. Mass uses the native coordinate-rotation spin in the Christodoulou formula; no AKV or evolution claim.')
(out/'figure-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
