"""Frozen actual C6 sampler, bounded matched coarse/fine export audit.

No custom blending callback, nonlinear solve, or runtime source change.
"""
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',required=True,type=Path)
ap.add_argument('--archive',required=True,type=Path)
ap.add_argument('--output',required=True,type=Path)
args=ap.parse_args();root=args.repository_root.resolve();archive=args.archive.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
started=time.monotonic();sys.path.insert(0,str(archive/'source_snapshot'))
import hyperboloidal_hispid as hispid
metadata=json.loads((archive/'report.json').read_text())
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==metadata['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('Matching frozen native bridge is required')
hispid.build_bridge=lambda **kwargs:(library,metadata['bridge_source_sha256'])
sampler_path=Path(__file__).resolve().parent/'source_snapshot/hyperboloidal_binary_sampler.py'
spec=importlib.util.spec_from_file_location('audited_actual_sampler',sampler_path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
BinaryCTTSampler=module.BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_binary_solver import operator_data
sampler=BinaryCTTSampler.from_archive(archive/'solution.npz',blend_radii=(.41,.49))
hard=BinaryCTTSampler(sampler.problem,sampler.problem.pack(sampler.core_coefficients,sampler.shell_coefficients),blend_radii=None)

def directions(n):
    mu,_=np.polynomial.legendre.leggauss(n);phi=2*np.pi*(np.arange(2*n+1)+.271)/(2*n+1)
    mm,pp=np.meshgrid(mu,phi,indexing='ij')
    return np.stack((mm,np.sqrt(1-mm*mm)*np.cos(pp),np.sqrt(1-mm*mm)*np.sin(pp)),axis=-1).reshape(-1,3)
def selector(points):
    output=[]
    for i in range(0,len(points),128):
        x=points[i:i+128];f=sampler.conformal(x);free=sampler.free_data.sample(x)
        op=CurvedCTTOperator(operator_data(free))
        v=np.column_stack((f['phi'],f['W']));g=np.concatenate((f['grad_phi'][:,None],f['grad_W']),axis=1)
        h=np.concatenate((f['hess_phi'][:,None],f['hess_W']),axis=1)
        H,M=op.physical_constraints(op.residual(v,g,h),f['phi'])
        inv=free['hinv']*(f['omega']**2/f['phi']**4)[:,None,None]
        N=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
        output.append((H,M,N))
    return tuple(np.concatenate([a[k] for a in output]) for k in range(3))
def stats(H,M,N):return dict(H_linf=float(np.max(abs(H))),M_covector_linf=float(np.max(abs(M))),M_norm_linf=float(max(N)))
def fd(callback,x,step):
    results=[cartesian_adm_constraints(callback,x[i:i+16],step) for i in range(0,len(x),16)]
    return tuple(np.concatenate([a[k] for a in results]) for k in ('H','M','M_norm'))
store={}
report=dict(status='actual-C6-sampler-export-diagnostic',archive=str(archive),archive_sha256=hashlib.sha256((archive/'solution.npz').read_bytes()).hexdigest(),
    source_sampler_path=str(sampler_path),original_sampler_path=str(root/'python/hyperboloidal_binary_sampler.py'),
    source_sampler_sha256=hashlib.sha256(sampler_path.read_bytes()).hexdigest(),native_bridge=str(library),
    native_bridge_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),bridge_source_sha256=metadata['bridge_source_sha256'],
    dependency_snapshot=str(archive/'source_snapshot'),configuration=sampler.archive_config,
    sampling_override=dict(blend_radii=[.41,.49]),normalization='Unscaled physical H and momentum metric norm; no mass multiplier.')

from scipy.fft import dct
from hyperboloidal_binary_solver import add_fixed_fields
core=sampler.core;c=sampler.core_coefficients
nt,ne,nm=core.coefficient_shape
axis_radius=core.b*(1+core.t)/(1-core.t)
irs=np.flatnonzero((axis_radius>.36)&(axis_radius<.51))
js=np.r_[np.arange(4),np.arange(ne-4,ne)]
report['selection']=dict(radial_indices=irs.tolist(),axis_radii=axis_radius[irs].tolist(),polar_indices=js.tolist(),polar_eta=core.eta[js].tolist(),nphi=core.nphi,modes=core.modes)

def evaluate_jets(x,jets,free=None):
    free=sampler.core_free_data.sample(x) if free is None else free
    op=CurvedCTTOperator(operator_data(free));v,g,h=add_fixed_fields(jets,free)
    residual=op.residual(v,g,h)
    H,M=op.physical_constraints(residual,v[:,0])
    inv=free['hinv']*(free['omega']**2/v[:,0]**4)[:,None,None]
    N=np.sqrt(np.maximum(0,np.einsum('nij,ni,nj->n',inv,M,M)))
    return dict(H=H,M=M,M_norm=N,raw=residual,op=op,value=v,gradient=g,hessian=h,free=free)
def project(raw,nphi):
    f=np.ones((nphi,nm));phi=2*np.pi*np.arange(nphi)/nphi
    for k,m in enumerate(core.modes[1:],1):f[:,k]=np.sqrt(2)*(np.cos(m*phi) if m>0 else np.sin(-m*phi))
    anchor=raw[:,:,0];coef=np.einsum('pk,ijpc->ijkc',f/nphi,raw-anchor[:,:,None]);coef[:,:,0]+=anchor
    back=np.einsum('pk,ijkc->ijpc',f,coef)
    return coef,back

i,j,k=np.meshgrid(irs,js,np.arange(core.nphi),indexing='ij');ids=((i*ne+j)*core.nphi+k).ravel();x=core.xyz[ids]
alljets=core.field_jets(c);native={k:v[ids] for k,v in alljets.items()};del alljets
free={k:v[ids] for k,v in sampler.problem.cf.items() if isinstance(v,np.ndarray) and v.shape[0]==core.npoints}
a=evaluate_jets(x,native,free);interp=core.sample(c,x,partials=sampler._core_partials);b=evaluate_jets(x,interp,free)
report['native_vs_sample']={k+'_linf':float(np.max(abs(native[k]-interp[k]))) for k in native}
report['native_vs_sample'].update(M_covector_linf=float(np.max(abs(a['M']-b['M']))),M_norm_native=float(a['M_norm'].max()),M_norm_sample=float(b['M_norm'].max()))
raw=a['raw'].reshape(len(irs),len(js),core.nphi,4);coef,back=project(raw,core.nphi)
weights=sampler.problem.cweights[irs][:,js]
report['native_projection']=dict(weighted_retained_linf=float(np.max(abs(coef*weights))),retained_unweighted_linf=float(np.max(abs(coef))),discarded_raw_linf=float(np.max(abs(raw-back))),physical=stats(a['H'],a['M'],a['M_norm']))
store.update(native_points=x,native_H=a['H'],native_M=a['M'],native_M_norm=a['M_norm'],native_raw=a['raw'],native_retained=coef)
# Oversample only azimuth at precisely the same meridional collocation rows.
np2=2*core.nphi+1;tt,ee,pp=np.meshgrid(core.t[irs],core.eta[js],2*np.pi*np.arange(np2)/np2,indexing='ij');xx=core._forward(tt,ee,pp).reshape(-1,3)
o=evaluate_jets(xx,core.sample(c,xx,partials=sampler._core_partials));oc,ob=project(o['raw'].reshape(len(irs),len(js),np2,4),np2)
report['azimuth_oversampling']=dict(nphi=np2,weighted_low_mode_change_linf=float(np.max(abs((oc-coef)*weights))),weighted_retained_linf=float(np.max(abs(oc*weights))),physical=stats(o['H'],o['M'],o['M_norm']))
print(json.dumps(dict(stage='native-projection',selection=report['selection'],native_vs_sample=report['native_vs_sample'],projection=report['native_projection'],azimuth=report['azimuth_oversampling'])),flush=True)
(out/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
# Cross radial/polar rows, midpoints, and the ordinary axis; all azimuths.
ss=list(core.radial_coordinate[irs]);st=['radial-row']*len(ss)
for ii in range(len(irs)-1):ss.append(.5*(core.radial_coordinate[irs[ii]]+core.radial_coordinate[irs[ii+1]]));st.append('radial-mid')
zs=[];zt=[]
for side in (-1,1):
    jj=np.arange(4) if side<0 else np.arange(ne-4,ne)
    zs.extend(core.polar_coordinate[jj]);zt.extend(['polar-row']*4)
    zs.extend(.5*(core.polar_coordinate[jj[:-1]]+core.polar_coordinate[jj[1:]]));zt.extend(['polar-mid']*3)
    zs.append(float(side));zt.append('axis')
ss,zs=np.array(ss),np.array(zs);tt=core._radial_map(ss)[0];ee=core._polar_map(zs)[0]
t,e,p=np.meshgrid(tt,ee,core.phi,indexing='ij');xx=core._forward(t,e,p).reshape(-1,3)
bb=evaluate_jets(xx,core.sample(c,xx,partials=sampler._core_partials))
labels=np.array([sr+'/'+pr for sr in st for pr in zt for ph in core.phi]);report['row_midpoint_categories']={}
for label in dict.fromkeys(labels):
    sel=labels==label;idx=np.flatnonzero(sel)[np.argmax(bb['M_norm'][sel])]
    report['row_midpoint_categories'][label]=dict(points=int(sel.sum()),**stats(bb['H'][sel],bb['M'][sel],bb['M_norm'][sel]),M_max_xyz=xx[idx].tolist())
store.update(cross_points=xx,cross_labels=labels,cross_H=bb['H'],cross_M=bb['M'],cross_M_norm=bb['M_norm'])
# At category maxima distinguish prescribed source, fixed split and numeric W.
ix=[]
for label in dict.fromkeys(labels):
    sel=np.flatnonzero(labels==label);ix.append(sel[np.argmax(bb['M_norm'][sel])])
xs=xx[ix];jj=core.sample(c,xs,partials=sampler._core_partials);q=evaluate_jets(xs,jj)
op=q['op'];f=q['free'];_,fixeddiv=op.geometry.longitudinal(f['W0'],f['dW0'],f['ddW0']);_,numericdiv=op.geometry.longitudinal(jj['values'][:,1:],jj['gradient'][:,1:],jj['hessian'][:,1:])
source=op.divM-(2/3)*(q['value'][:,0]**6/op.safe_o**3)[:,None]*op.raised_grad_K
parts={}
for name,value in [('prescribed_source',source),('fixed_W0',fixeddiv),('numerical_W',numericdiv)]:
    rr=np.column_stack((np.zeros(len(xs)),value));_,mm=op.physical_constraints(rr,q['value'][:,0]);parts[name]=mm.tolist()
report['source_at_category_maxima']=dict(points=xs.tolist(),labels=list(dict.fromkeys(labels)),parts=parts,total_M=q['M'].tolist())
print(json.dumps(dict(stage='row-midpoint',categories=report['row_midpoint_categories'])),flush=True)
# Tensor-product Chebyshev coefficients, including each signed low-m mode.
def cheb_coeff(values):
    a=dct(dct(values[::-1,::-1],type=2,axis=0),type=2,axis=1)/(nt*ne);a[0]*=.5;a[:,0]*=.5;return a
cc=cheb_coeff(c)
report['coefficient_tails']={}
for mode in [0,1,-1,2,-2]:
    k=core.modes.index(mode);a=cc[:,:,k,1:];whole=float(np.linalg.norm(a))
    report['coefficient_tails'][str(mode)]=dict(full_l2=whole,radial_last4=float(np.linalg.norm(a[-4:])),polar_last4=float(np.linalg.norm(a[:,-4:])),radial_last20pct=float(np.linalg.norm(a[-max(1,nt//5):])),polar_last20pct=float(np.linalg.norm(a[:,-max(1,ne//5):])))
store['modal_chebyshev_coefficients']=cc
# Independently differentiate the same interpolating polynomial in Chebyshev
# coefficient space, avoiding interpolate(nodal D@c), at preidentified points.
probe=np.array([[.42997850017916606,-.004299928333691666,0.],[.43,0,0],xs[0],xs[-1]])
coord=core._coordinate_jets(probe);X=2*coord[0]-1;Z=coord[1]
from numpy.polynomial.chebyshev import chebder,chebval2d
partials=[]
for ds,dz in [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]:
    ac=chebder(chebder(cc,m=ds,axis=0),m=dz,axis=1)*2**ds
    vals=chebval2d(X,Z,ac).transpose(2,0,1)
    partials.append(vals)
chebjets=core._assemble(partials,coord,core._basis_jets(probe,coord),(4,));usual=core.sample(c,probe,partials=sampler._core_partials)
qa,qb=evaluate_jets(probe,chebjets),evaluate_jets(probe,usual)
report['independent_chebyshev_derivatives']=dict(points=probe.tolist(),**{k+'_difference_linf':float(np.max(abs(chebjets[k]-usual[k]))) for k in usual},M_covector_difference_linf=float(np.max(abs(qa['M']-qb['M']))),M_norm_direct=qa['M_norm'].tolist(),M_norm_nodal=qb['M_norm'].tolist())
report['elapsed_seconds']=time.monotonic()-started
report['limits']='Read-only frozen-state causal diagnostic. Complete Cartesian residual precedes any row projection. Row/midpoint probes are finite and do not qualify a solution.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'profiles.npz',**store);(out/'audit_script.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(stage='complete',seconds=report['elapsed_seconds'],cheb=report['independent_chebyshev_derivatives'],tails=report['coefficient_tails'])),flush=True)
