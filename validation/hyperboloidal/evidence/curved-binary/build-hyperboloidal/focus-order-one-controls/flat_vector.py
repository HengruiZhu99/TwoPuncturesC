"""Actual projected flat vector operator, eliminating exact outer Dirichlet rows."""
import json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigvals,svdvals
from hyperboloidal_prolate import ProlatePunctureGrid
out=Path(__file__).resolve().parent;report={};started=time.monotonic()
for order in (None,1):
 g=ProlatePunctureGrid(.2,.5,8,10,2,azimuth_points=9,focus_order=order)
 shape=g.coefficient_shape+(3,);full=int(np.prod(shape));line=shape[1]*shape[2]*3;N=full-line
 A=np.empty((N,N));batch=24
 for start in range(0,N,batch):
  count=min(batch,N-start);c=np.zeros((full,count));c[np.arange(start,start+count),np.arange(count)]=1
  c=c.reshape(shape+(count,))
  c[-1]=-np.einsum('i,ijmcb->jmcb',g.outer_weights[:-1],c[:-1])/g.outer_weights[-1]
  h=g.field_jets(c)['hessian']
  raw=np.trace(h,axis1=-2,axis2=-1)+np.einsum('pjbij->pib',h)/3
  A[:,start:start+count]=g.project(raw)[:-1].reshape(N,count)
 factor=np.repeat(g.mode_factors[:-1,...,None],3,axis=-1).reshape(-1)
 physical=A/factor[None,:]
 ev=eigvals(physical,check_finite=False);small=np.argsort(abs(ev))[:8]
 singular=svdvals(physical,check_finite=False)
 result=dict(unknowns=N,nearest_eigenvalues=[[float(ev[k].real),float(ev[k].imag)] for k in small],
             positive_real_count=int(np.sum(ev.real>1e-7)),max_real=float(ev.real.max()),
             singular_extremes=[float(singular[0]),float(singular[-1])],seconds=time.monotonic()-started)
 report[str(order)]=result;(out/'flat_vector.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({str(order):result}),flush=True)
