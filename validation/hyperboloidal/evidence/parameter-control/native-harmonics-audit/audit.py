import ctypes,hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import sph_harm
from numpy.polynomial.legendre import leggauss

here=Path(__file__).resolve().parent
lib=ctypes.CDLL(str(here/'native.so'))
fn=lib.evaluate
fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.POINTER(ctypes.c_double)]
theta=np.arccos(leggauss(48)[0]);phi=.271
rows=[]
for ell in (20,24,28,32):
  error=np.zeros(6);location=[None]*6
  for m in range(-ell,ell+1):
    ref=sph_harm(m,ell,phi,theta)
    dt=np.zeros_like(ref)
    if m<ell:dt+=.5*np.sqrt((ell-m)*(ell+m+1))*np.exp(-1j*phi)*sph_harm(m+1,ell,phi,theta)
    if m>-ell:dt-=.5*np.sqrt((ell+m)*(ell-m+1))*np.exp(1j*phi)*sph_harm(m-1,ell,phi,theta)
    dtt=(-ell*(ell+1)+m*m/np.sin(theta)**2)*ref-np.cos(theta)/np.sin(theta)*dt
    oracle=np.array([ref,dt,1j*m*ref,dtt,-m*m*ref,1j*m*dt]).T
    for j,t in enumerate(theta):
      v=np.zeros(12);fn(ell,m,float(t),phi,v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
      z=v[::2]+1j*v[1::2]
      e=abs(z-oracle[j]);changed=e>error
      for k in np.flatnonzero(changed):location[k]=dict(m=m,theta=float(t))
      error=np.maximum(error,e)
  rows.append(dict(ell=ell,max_abs_errors=dict(zip(['Y','theta','phi','theta2','phi2','theta_phi'],error.tolist())),locations=location))
source=Path('/Users/hz0693/.codex/worktrees/scri-ko01/hyperboloidal/src/utils/spherical_harm.hpp')
result=dict(note='Actual native header compiled with scalar CPU std-math aliases. Compare each unit-normalized harmonic and derivative, not an actual horizon weighted sum.',source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rows=rows)
(here/'report.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
