"""Read-only modal and overlap audit of a frozen saved binary state."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import dctn,dct
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repository-root',type=Path,default=Path(__file__).resolve().parents[3])
parser.add_argument('--archive',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--bridge-library',type=Path)
parser.add_argument('--bridge-receipt',type=Path)
args=parser.parse_args()
root,archive,out=args.repository_root.resolve(),args.archive.resolve(),args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
receipts=[args.bridge_receipt] if args.bridge_receipt else (root/'build-hyperboloidal/hispid-bridge').glob('*.json')
for receipt in receipts:
 candidate=json.loads(receipt.read_text())
 if candidate['sources']==metadata['bridge_source_sha256']:
  library=args.bridge_library or receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('no bridge library matches frozen source hashes')
hispid.build_bridge=lambda **kw:(library,metadata['bridge_source_sha256'])
from hyperboloidal_binary_solver import build_binary_problem
started=time.monotonic()
data=np.load(archive/'solution.npz',allow_pickle=False)
p=build_binary_problem(json.loads(str(data['configuration'].item())))
c,s=p.unpack(data['solution']);g=p.core;sg=p.exterior
nt,ne,nm,_=c.shape
cc=dctn(c[::-1,::-1],type=2,axes=(0,1))/(nt*ne);cc[0]*=.5;cc[:,0]*=.5
Vs=np.polynomial.chebyshev.chebvander(2*g.radial_coordinate-1,nt-1)
Vz=np.polynomial.chebyshev.chebvander(g.polar_coordinate,ne-1)
def nodal(a):return np.einsum('ia,jb,abmc->ijmc',Vs,Vz,a,optimize=True)
def maximum(v):return float(np.max(abs(v)))
def spectrum(a,axis):return np.sqrt(np.sum(a*a,axis=tuple(i for i in range(3) if i!=axis))).tolist()
def fractions(a,mask):
 num=np.sqrt(np.sum(a[mask]**2,axis=(0,1)));den=np.sqrt(np.sum(a*a,axis=(0,1,2)))
 return (num/np.maximum(den,1e-300)).tolist()
report=dict(archive=str(archive),native_bridge=str(library),configuration=metadata['configuration'],
            coefficient_roundtrip_linf=maximum(nodal(cc)-c),
            core_radial_coefficient_l2=spectrum(cc,0),core_polar_coefficient_l2=spectrum(cc,1),
            core_mode_coefficient_l2=spectrum(cc,2),fields=['scalar','Wx','Wy','Wz'])

profiles=np.load(archive/'independent-validation-01/profiles.npz',allow_pickle=False)
points=profiles['overlap_points'];normal=points/np.linalg.norm(points,axis=1)[:,None]
coreplan=g.plan(points);shellplan=p.shell.plan(points)
core=coreplan.field_jets(c);shell=shellplan.field_jets(s)
difference=core['values']-shell['values'];dg=core['gradient']-shell['gradient']
normal_difference=np.einsum('pci,pi->pc',dg,normal)
report['overlap_baseline']=dict(value_linf=np.max(abs(difference),axis=0).tolist(),normal_gradient_linf=np.max(abs(normal_difference),axis=0).tolist())
bands={}
for name,axis,count in [('radial_last4',0,4),('polar_last4',1,4),('radial_last20pct',0,nt-int(.8*nt)),('polar_last20pct',1,ne-int(.8*ne))]:
 tail=np.zeros_like(cc)
 if axis==0:tail[-count:]=cc[-count:]
 else:tail[:,-count:]=cc[:,-count:]
 delta=coreplan.field_jets(nodal(tail));dn=np.einsum('pci,pi->pc',delta['gradient'],normal)
 bands[name]=dict(coefficient_l2_fraction=(np.sqrt(np.sum(tail*tail,axis=(0,1,2)))/np.maximum(np.sqrt(np.sum(cc*cc,axis=(0,1,2))),1e-300)).tolist(),
                  overlap_value_contribution_linf=np.max(abs(delta['values']),axis=0).tolist(),
                  overlap_normal_gradient_contribution_linf=np.max(abs(dn),axis=0).tolist(),
                  overlap_laplacian_contribution_linf=np.max(abs(np.trace(delta['hessian'],axis1=-2,axis2=-1)),axis=0).tolist(),
                  mismatch_after_removing_band_value_linf=np.max(abs(difference-delta['values']),axis=0).tolist(),
                  mismatch_after_removing_band_normal_linf=np.max(abs(normal_difference-dn),axis=0).tolist())
report['core_tail_sensitivity']=bands

# Independent Chebyshev coefficient differentiation checks the sampling
# matrix path on this actual non-polynomial solved state.
scoord,zcoord=coreplan.coordinate[:2]
partial=[]
for ds,dz in [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]:
 a=np.polynomial.chebyshev.chebder(cc,m=ds,axis=0)*2**ds if ds else cc.copy()
 if dz:a=np.polynomial.chebyshev.chebder(a,m=dz,axis=1)
 T=np.polynomial.chebyshev.chebvander(2*scoord-1,len(a)-1)
 Z=np.polynomial.chebyshev.chebvander(zcoord,a.shape[1]-1)
 partial.append(np.einsum('pi,pj,ijmc->pmc',T,Z,a,optimize=True))
independent=g._assemble(partial,coreplan.coordinate,coreplan.basis,(4,))
report['independent_DCT_derivative_vs_sampler']={key:maximum(independent[key]-core[key]) for key in core}

# Verify both interface equations independently and probe between their
# collocation directions. Fixed analytic fields cancel between both patches.
core_boundary=g.outer_values(c)-p.shell.plan(g.outer_xyz).values(s)
shell_boundary=sg.evaluate(s)[0]-g.plan(sg.xyz[0]).values(c)
eta=np.linspace(-.993,.993,71);phi=2*np.pi*(np.arange(19)+.271)/19
ee,pp=np.meshgrid(eta,phi,indexing='ij');boundary_points=g._forward(g.tmax,ee,pp).reshape(-1,3)
offcore=g.sample(c,boundary_points)['values']-p.shell.sample(s,boundary_points)['values']
report['interface_value_audit']=dict(core_collocation_linf=np.max(abs(core_boundary),axis=0).tolist(),
 shell_collocation_linf=np.max(abs(shell_boundary),axis=0).tolist(),core_between_nodes_linf=np.max(abs(offcore),axis=0).tolist())

shell_report=[]
for block,rows in enumerate(sg.domains):
 a=dct(s[rows][::-1],type=1,axis=0)/(len(s[rows])-1);a[[0,-1]]*=.5
 power=np.array([np.sum(s[rows][:,sg.ell==ell]**2,axis=(0,1)) for ell in range(sg.lmax+1)])
 shell_report.append(dict(bounds=sg.radial_bounds[block:block+2].tolist(),
  radial_last4_l2_fraction=(np.sqrt(np.sum(a[-4:]**2,axis=(0,1)))/np.maximum(np.sqrt(np.sum(a*a,axis=(0,1))),1e-300)).tolist(),
  ell4_l2_fraction=(np.sqrt(power[-1])/np.maximum(np.sqrt(np.sum(power,axis=0)),1e-300)).tolist(),
  l2_by_ell=np.sqrt(power).tolist()))
report['shell_by_domain']=shell_report
# Resolve the complete spherical spectrum of the current core trace at the
# shell inner surface; increasing azimuthal m alone cannot retain high ell.
from numpy.polynomial.legendre import leggauss
from hyperboloidal_verify import real_harmonic_values_and_tangents
mu,wmu=leggauss(64);az=2*np.pi*(np.arange(129)+.173)/129
mm,aa=np.meshgrid(mu,az,indexing='ij')
directions=np.stack((np.sqrt(1-mm*mm)*np.cos(aa),np.sqrt(1-mm*mm)*np.sin(aa),mm),axis=-1).reshape(-1,3)
weights=np.repeat(wmu,len(az))*2*np.pi/len(az)
trace=g.plan(sg.r[0]*directions).values(c)
Y,_=real_harmonic_values_and_tangents(20,directions)
harmonics=np.einsum('pa,pc,p->ac',Y,trace-trace[0],weights,optimize=True)
harmonics[0]+=np.sqrt(4*np.pi)*trace[0]
trace_report={}
for ell in (4,8,12,16,20):
 reconstructed=np.einsum('pa,ac->pc',Y[:,:((ell+1)**2)],harmonics[:((ell+1)**2)],optimize=True)
 trace_report[str(ell)]=dict(absolute_linf=np.max(abs(trace-reconstructed),axis=0).tolist(),
                           absolute_sphere_rms=np.sqrt(np.einsum('pc,p->c',(trace-reconstructed)**2,weights)/(4*np.pi)).tolist())
report['core_inner_trace_spherical_truncation']=trace_report
report['core_inner_trace_projection_quadrature']=[64,129]
report['seconds']=time.monotonic()-started
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(out/'spectra.npz',core_chebyshev_coefficients=cc,overlap_points=points,
                   overlap_difference=difference,overlap_normal_difference=normal_difference)
print(json.dumps({k:v for k,v in report.items() if k not in ('core_radial_coefficient_l2','core_polar_coefficient_l2','core_mode_coefficient_l2','shell_by_domain')},indent=2))
