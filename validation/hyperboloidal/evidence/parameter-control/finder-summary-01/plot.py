"""Recorded FastFlow residual histories, without interpreting stalled charges."""
import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent;base=out.parent
fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained')
cases=[('fine-baseline-l12-n16-01',12,16,'#a23b3b'),
 ('fine-angular-l20-n24-01',20,24,'#b67a22'),
 ('fine-angular-l32-n40-hole0-01',32,40,'#2166ac'),
 ('fine-angular-l36-n48-01',36,48,'#237b4b')]
sources={}
for name,L,N,color in cases:
 p=base/name/'hole-0.iterations.jsonl';a=[json.loads(s) for s in p.read_text().splitlines()]
 x=[v['iteration'] for v in a];y=[v['expansion_rms'] for v in a]
 ax.semilogy(x,y,color=color,lw=1.6,label=rf'$\ell_{{\max}}={L},\ N_\theta={N}$')
 if L in (12,20):ax.plot(x[-1],y[-1],marker='x',color=color,ms=7)
 else:ax.plot(x[-1],y[-1],marker='o',color=color,ms=5)
 sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
ax.axhline(1e-8,color='.25',ls='--',lw=1,label='Acceptance threshold')
ax.set(xlabel='Completed FastFlow iteration',ylabel=r'Outgoing-expansion RMS [code inverse length]',
       title='Corrected fine binary: surface angular resolution',ylim=(5e-9,.25),xlim=(0,245))
ax.legend(loc='upper right',fontsize=9,frameon=False)
ax.grid(True,which='major',lw=.4,alpha=.3)
fig.savefig(out/'fastflow-angular-convergence.png',dpi=180)
fig.savefig(out/'fastflow-angular-convergence.pdf')
(out/'figure-receipt.json').write_text(json.dumps(dict(source_sha256=sources,
 qualification='One independently measured horizon shown; both holes have matched accepted L32/L36 results in cited receipts. Cross markers are unaccepted truncation plateaus, circles are accepted horizons. All four cases use unchangedflowalpha .02 and RMSgate1e-8. No initial-data/evolution scheme modifications.',
 figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('fastflow-angular-convergence.*')}),indent=2)+'\n')
