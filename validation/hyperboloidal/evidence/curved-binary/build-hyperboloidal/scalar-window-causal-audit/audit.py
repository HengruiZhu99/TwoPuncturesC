"""Read-only analysis of a saved core's artificial scalar-window tail.

This is an algebraic representation diagnostic, not a solve or a validated
alternative initial-data state. Frozen Python and a hash-matched native ABI
are used. No physical free data or archive is modified.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.fft import dctn

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',type=Path,required=True)
ap.add_argument('--archive',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
args=ap.parse_args();root=args.repository_root.resolve();archive=args.archive.resolve();out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('No matching native bridge')
hispid.build_bridge=lambda **kw:(library,metadata['bridge_source_sha256'])
from hyperboloidal_binary_solver import build_binary_problem
start=time.monotonic();z=np.load(archive/'solution.npz',allow_pickle=False)
p=build_binary_problem(json.loads(str(z['configuration'].item())));c,s=p.unpack(z['solution']);g=p.core
nt,ne,nm,_=c.shape
def transform(v):
    a=dctn(v[::-1,::-1],type=2,axes=(0,1))/(nt*ne);a[0]*=.5;a[:,0]*=.5;return a
def norm(v):return float(np.linalg.norm(v.ravel()))
F=p.cf['outer_weight'];omega=p.cf['omega'];a=np.sqrt(omega)*p.cf['psi_seed']-1
delta=(F-1)*a
constant_delta=(F-1)*(np.sqrt(omega/p.free_data.k)-1)
cc=transform(c[...,0]);dd=transform(g.fit_values(delta));dc=transform(g.fit_values(constant_delta))
report=dict(archive=str(archive),native_library=str(library),configuration=metadata['configuration'],
    status='diagnostic-only-representation-relabeling-no-solve',
    definition='delta=phi0_old-sqrt(Omega)*psi_seed=(F-1)*(sqrt(Omega)*psi_seed-1); hypothetical u_new=u_old+delta. h/M/K/Omega unchanged.',
    max_abs_delta=float(np.max(abs(delta))),constant_baseline=float(np.sqrt(omega[0]/p.free_data.k)-1),
    min_outer_weight=float(F.min()),bands={},radial_spectrum_before=np.sqrt(np.sum(cc*cc,axis=(1,2))).tolist(),
    radial_spectrum_after=np.sqrt(np.sum((cc+dd)**2,axis=(1,2))).tolist())
for name,axis,count in [('radial_last4',0,4),('radial_last20pct',0,nt-int(.8*nt)),('radial_upperhalf',0,nt//2),('polar_last4',1,4)]:
    sl=[slice(None)]*3;sl[axis]=slice(-count,None);sl=tuple(sl)
    x,y,b=cc[sl],dd[sl],dc[sl]
    report['bands'][name]=dict(before=norm(x),after=norm(x+y),ratio=norm(x+y)/norm(x),
        scalar_window_term=norm(y),constant_only_after=norm(x+b),
        correlation=float(np.sum(x*y)/(norm(x)*norm(y))),
        full_window_fraction_of_term=float(norm(b)/norm(y)))

# Derivative representability of the scalar-window piece at saved off-grid
# overlap points. Its exact jets follow from the existing analytic provider.
v=np.load(archive/'independent-validation-01/profiles.npz',allow_pickle=False)
x=v['overlap_points'];f=p.free_data.sample(x);normal=x/np.linalg.norm(x,axis=1)[:,None]
o=np.sqrt(f['omega']);exact=f['phi0']-o*f['psi_seed']
exactgrad=f['dphi0']-o[:,None]*f['dpsi_seed'] # Omega is constant in this overlap.
exacthess=f['ddphi0']-o[:,None,None]*f['ddpsi_seed']
plan=g.plan(x);dj=plan.field_jets(g.fit_values(delta));cj=plan.field_jets(c);sj=p.shell.plan(x).field_jets(s)
normal_error=np.einsum('pi,pi->p',dj['gradient']-exactgrad,normal)
oldnormal=np.einsum('pi,pi->p',cj['gradient'][:,0]-sj['gradient'][:,0],normal)
report['overlap_window_interpolation_error']=dict(value_linf=float(np.max(abs(dj['values']-exact))),
    normal_gradient_linf=float(np.max(abs(normal_error))),
    hessian_linf=float(np.max(abs(dj['hessian']-exacthess))),
    laplacian_linf=float(np.max(abs(np.trace(dj['hessian']-exacthess,axis1=-2,axis2=-1)))),
    baseline_core_shell_normal_linf=float(np.max(abs(oldnormal))),
    normal_error_correlation=float(np.dot(normal_error,oldnormal)/(np.linalg.norm(normal_error)*np.linalg.norm(oldnormal))))

# Separate true represented equation residuals by global radius. These use
# the same curved CTT operator as the solve; they are selectors only.
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_binary_solver import operator_data,add_fixed_fields
az=2*np.pi*(np.arange(33)+.317)/33;mu=np.linspace(-.977,.977,29)
mm,aa=np.meshgrid(mu,az,indexing='ij')
directions=np.stack((mm,np.sqrt(1-mm*mm)*np.cos(aa),np.sqrt(1-mm*mm)*np.sin(aa)),axis=-1).reshape(-1,3)
radii=[.12,.20,.24,.28,.32,.36,.38,.40,.42,.44,.45,.46,.48,.50,.52,.535]
rows=[]
for radius in radii:
    x=radius*directions
    mask=(x[:,0]/g.major_radius)**2+np.sum((x[:,1:]/g.transverse_radius)**2,axis=1)<.99999
    x=x[mask]
    if not len(x):continue
    free=p.free_data.sample(x);jets=g.sample(c,x);vv,gg,hh=add_fixed_fields(jets,free)
    op=CurvedCTTOperator(operator_data(free));rr,ff=op.residual(vv,gg,hh,return_fields=True)
    H,M=op.physical_constraints(rr,ff['phi'])
    # Nodal-matched scalar relabeling: compare derivatives after projecting
    # delta into the saved polynomial space. This does NOT solve new rows.
    # The difference is exactly delta_interpolant-delta, not new free data.
    dj=g.sample(g.fit_values(delta),x)
    root_o=np.sqrt(free['omega'])
    ev=free['phi0']-root_o*free['psi_seed']
    eg=free['dphi0']-root_o[:,None]*free['dpsi_seed']
    eh=free['ddphi0']-root_o[:,None,None]*free['ddpsi_seed']
    vv[:,0]+=dj['values']-ev
    gg[:,0]+=dj['gradient']-eg
    hh[:,0]+=dj['hessian']-eh
    newrr,newff=op.residual(vv,gg,hh,return_fields=True)
    newH,newM=op.physical_constraints(newrr,newff['phi'])
    rows.append(dict(radius=radius,npoints=len(x),H_linf=float(np.max(abs(H))),H_rms=float(np.sqrt(np.mean(H*H))),
                     M_covector_linf=float(np.max(abs(M))),
                     phi0_gradient_linf=float(np.max(abs(free['dphi0']))),phi0_hessian_linf=float(np.max(abs(free['ddphi0']))),
                     metric_curvature_linf=float(np.max(abs(free['R']))),
                     scalar_relabel_only_H_linf=float(np.max(abs(newH))),
                     scalar_relabel_only_H_rms=float(np.sqrt(np.mean(newH*newH))),
                     scalar_relabel_only_M_covector_linf=float(np.max(abs(newM)))))
report['core_radial_selector']=rows
report['seconds']=time.monotonic()-start
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(out/'spectra.npz',scalar_chebyshev=cc,window_chebyshev=dd,constant_chebyshev=dc)
print(json.dumps(report,indent=2))
