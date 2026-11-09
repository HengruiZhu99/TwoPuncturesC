"""Common-surface, enlarged-test-space audit of two saved CW eigenfunctions.

This independently contracts covariant Hessians/gradients on a common finer
quadrature. It does not rerun an eigensolver or change geometry. The weak
residual uses each saved eigenvalue, and is measured in the enlarged B-dual
norm, including modes absent from the solved system. Mode-block residual
norms are diagnostics and are NOT orthogonal additive contributions.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve_triangular
from scipy.linalg.blas import dsyrk


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode_audit(akv, surface, geometry, solutions, *, test_lmax, ntheta,
               nphi=None, critical_seeds=194, chunk_size=256):
    """Return metrics and arrays for already normalized saved potentials."""
    nphi = nphi or 2*ntheta
    if test_lmax < max(s['settings']['lmax'] for s in solutions)+2:
        raise ValueError('test degree must exceed every saved trial degree by at least two')
    if ntheta < test_lmax+3 or nphi < 2*test_lmax+3:
        raise ValueError('independent quadrature must resolve enlarged test space')
    mu,qw=leggauss(ntheta)
    theta,phi=np.meshgrid(np.arccos(mu),np.arange(nphi)*2*np.pi/nphi,indexing='ij')
    theta,phi=theta.ravel(),phi.ravel()
    w=np.repeat(qw,nphi)*2*np.pi/nphi
    g=akv.surface_geometry(surface,geometry,theta,phi,w)
    if min(g['curvature'])<=0:raise ValueError('nonpositive independent CW weight')
    nm=(test_lmax+1)**2-1
    coefficients=np.zeros((len(solutions),nm))
    for j,solution in enumerate(solutions):
        c=np.array(solution['coefficients'])
        coefficients[j,:len(c)-1]=c[1:]
    aw=np.zeros_like(coefficients);bw=np.zeros_like(coefficients)
    B=np.zeros((nm,nm));gradients=np.empty((len(theta),len(solutions),2))
    potentials=np.empty((len(theta),len(solutions)))
    gauge=np.zeros((len(solutions),3))
    for start in range(0,len(theta),chunk_size):
        sl=slice(start,min(start+chunk_size,len(theta)))
        Y,dY,ddY=akv.harmonic_jets(test_lmax,theta[sl],phi[sl])
        Y,dY,ddY=Y[:,1:],dY[:,1:],ddY[:,1:]
        iq,q,da,R=(g[k][sl] for k in ('inverse','metric','weights','curvature'))
        H=ddY-np.einsum('pcab,pmc->pmab',g['connection'][sl],dY)
        lap=np.einsum('pab,pmab->pm',iq,H)
        H-=.5*lap[...,None,None]*q[:,None,:,:]
        candidateH=np.einsum('sm,pmab->psab',coefficients,H)
        raised=np.einsum('pac,pbd,pscd->psab',iq,iq,candidateH)
        aw+=2*np.einsum('p,pmab,psab->sm',da,H,raised)
        candidateG=np.einsum('sm,pma->psa',coefficients,dY)
        raisedG=np.einsum('pab,psb->psa',iq,candidateG)
        bw+=np.einsum('p,pma,psa->sm',da*R,dY,raisedG)
        gradients[sl]=candidateG
        potentials[sl]=np.einsum('pm,sm->ps',Y,coefficients)
        frame=np.linalg.cholesky(iq)
        orth=np.einsum('pma,pai->pmi',dY,frame)
        for component in range(2):
            v=orth[...,component]*np.sqrt(da*R)[:,None]
            gram=dsyrk(1.,np.asfortranarray(v),trans=1,lower=0)
            B+=np.triu(gram)+np.triu(gram,1).T
        # Exact gradients of three unrelated real harmonics must have zero
        # integral against a divergence-free field on a closed surface.
        probes=dY[:,[0,7,12],:]
        xi=np.stack((candidateG[...,1],-candidateG[...,0]),axis=-1)/np.sqrt(g['determinant'][sl])[:,None,None]
        gauge+=np.einsum('p,psa,pja->sj',da,xi,probes)/(8*np.pi)
    B=.5*(B+B.T);L=np.linalg.cholesky(B)
    ell=np.array([l for l in range(1,test_lmax+1) for _ in range(2*l+1)])
    metrics=[]; arrays=dict(theta=theta,phi=phi,points=g['points'],weights=g['weights'],
                            curvature=g['curvature'],potentials=potentials,gradients=gradients)
    for j,solution in enumerate(solutions):
        c=coefficients[j]; mu0=solution['eigenvalues'][0]
        bn=float(np.sum(c*bw[j])); an=float(np.sum(c*aw[j])); rayleigh=an/bn
        residual=aw[j]-mu0*bw[j]
        rayres=aw[j]-rayleigh*bw[j]
        dual=float(np.linalg.norm(solve_triangular(L,residual,lower=True))/np.sqrt(bn))
        raydual=float(np.linalg.norm(solve_triangular(L,rayres,lower=True))/np.sqrt(bn))
        retained=(solution['settings']['lmax']+1)**2-1
        blocks={}
        for name,indices in (('retained',slice(0,retained)),('unresolved',slice(retained,None))):
            sub=B[indices,indices];r=residual[indices]
            blocks[name]=float(np.linalg.norm(solve_triangular(np.linalg.cholesky(sub),r,lower=True))/np.sqrt(bn))
        critical,converged=akv._critical_points(np.r_[0.,c],test_lmax,critical_seeds)
        span=max(p['value'] for p in critical)-min(p['value'] for p in critical) if critical else None
        vector=np.einsum('pia,pa->pi',g['tangents'],
            np.stack((gradients[:,j,1],-gradients[:,j,0]),axis=-1)/np.sqrt(g['determinant'])[:,None])
        flux=np.einsum('pij,pj->pi',g['K_cov'],g['normal'])
        spin=float(np.sum(g['weights']*np.einsum('pi,pi->p',flux,vector))/(8*np.pi))
        mass=float(np.sqrt(g['area']/(16*np.pi)+4*np.pi*spin**2/g['area']))
        metrics.append(dict(trial_lmax=solution['settings']['lmax'],native_eigenvalue=mu0,
            common_rayleigh=rayleigh,eigenvalue_shift=rayleigh-mu0,
            B_norm_squared=bn,weak_residual_B_dual=dual,rayleigh_residual_B_dual=raydual,
            weak_residual_over_saved_gap=dual/solution['eigen_gap'],
            block_B_dual=blocks,block_caveat='B couples blocks: these squared norms do not add',
            weak_residual_l2_by_ell=[float(np.linalg.norm(residual[ell==l])) for l in range(1,test_lmax+1)],
            normalized_coefficient_power_by_ell=[float(np.sum(c[ell==l]**2)) for l in range(1,test_lmax+1)],
            exact_gradient_spin_shifts=gauge[j].tolist(),
            critical_points_found=len(critical),critical_starts_converged=converged,
            critical_seeds=critical_seeds,normalized_potential_range=span,
            normalization_relative_defect=None if span is None else 2*np.pi*span/g['area']-1,
            area=g['area'],signed_spin=spin,christodoulou_mass=mass,dimensionless_spin=spin/mass**2,
            spin_change_from_saved=spin-solution['signed_spin'],
            mass_change_from_saved=mass-solution['christodoulou_mass']))
        arrays[f'weak_residual_{j}']=residual
        arrays[f'coefficients_{j}']=c
    pairs=[]
    for j in range(1,len(solutions)):
        cross=float(np.sum(coefficients[0]*bw[j]));bn0=metrics[0]['B_norm_squared'];bn1=metrics[j]['B_norm_squared']
        sign=1 if cross>=0 else -1
        cosine=float(np.clip(abs(cross)/np.sqrt(bn0*bn1),0,1))
        delta=gradients[:,j]*sign-gradients[:,0]
        norm=lambda v:float(np.sum(g['weights']*np.einsum('pa,pab,pb->p',v,g['inverse'],v)))
        pairs.append(dict(first=0,second=j,comparison_sign_alignment=sign,
            B_overlap_cosine=cosine,B_principal_angle=float(np.arccos(cosine)),
            physical_vector_relative_L2=float(np.sqrt(norm(delta)/norm(gradients[:,0]))),
            spin_difference=metrics[j]['signed_spin']-metrics[0]['signed_spin'],
            mass_difference=metrics[j]['christodoulou_mass']-metrics[0]['christodoulou_mass'],
            chi_difference=metrics[j]['dimensionless_spin']-metrics[0]['dimensionless_spin']))
    report=dict(status='complete',test_lmax=test_lmax,ntheta=ntheta,nphi=nphi,
        area=g['area'],curvature_min=float(min(g['curvature'])),
        gauss_bonnet_relative_error=float(abs(np.sum(g['weights']*g['curvature'])/(8*np.pi)-1)),
        candidates=metrics,pairs=pairs,
        scope='Finite enlarged-space and common-quadrature audit, not a continuum error bound or exhaustive critical-point proof.')
    return report,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=Path,required=True)
    parser.add_argument('--second',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--test-lmax',type=int,default=28)
    parser.add_argument('--ntheta',type=int,default=64)
    parser.add_argument('--nphi',type=int)
    parser.add_argument('--critical-seeds',type=int,default=194)
    args=parser.parse_args()
    paths=[args.first.resolve(),args.second.resolve()]
    reports=[json.loads(p.read_text()) for p in paths]
    if any(not r.get('valid') or r.get('akv_source_changes') for r in reports):
        raise ValueError('two source-stable qualified reports required')
    if reports[0]['archive_sha256']!=reports[1]['archive_sha256']:
        raise ValueError('common-geometry comparison requires one identical archive')
    snapshot=Path(reports[0]['source_snapshot'])
    if snapshot!=Path(reports[1]['source_snapshot']):
        raise ValueError('geometry snapshot mismatch')
    for left,right in zip(reports[0]['horizons'],reports[1]['horizons']):
        if left['hole_index']!=right['hole_index'] or left['native_trial_sha256']!=right['native_trial_sha256']:
            raise ValueError('the accepted native surface must be identical in both reports')
    archive=Path(reports[0]['solution']);parent=archive.parent
    if (parent/'export-receipt.json').exists():
        parent=Path(json.loads((parent/'export-receipt.json').read_text())['parent_archive']).parent
    metadata=json.loads((parent/'report.json').read_text())
    for name,expected in metadata['implementation_sha256'].items():
        if digest(snapshot/name)!=expected:raise ValueError('changed frozen geometry source')
    native=Path(reports[0]['native_seed_library'])
    if digest(native)!=reports[0]['native_seed_library_sha256'] or digest(archive)!=reports[0]['archive_sha256']:
        raise ValueError('geometry archive/native library identity mismatch')
    sys.path.insert(0,str(snapshot))
    import hyperboloidal_hispid as hispid
    hispid.build_bridge=lambda **kw:(native,metadata['bridge_source_sha256'])
    if 'cpu_backend' in metadata:
        import hyperboloidal_cpu as cpu
        cpu.bind(metadata['cpu_backend'])
    from hyperboloidal_binary_sampler import BinaryCTTSampler
    sampler=BinaryCTTSampler.from_archive(archive)
    module=paths[0].parent/'akv_source_snapshot/hyperboloidal_akv.py'
    other=paths[1].parent/'akv_source_snapshot/hyperboloidal_akv.py'
    if digest(module)!=digest(other):raise ValueError('AKV implementations differ')
    spec=importlib.util.spec_from_file_location('saved_akv_observer',module)
    akv=importlib.util.module_from_spec(spec);spec.loader.exec_module(akv)
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,args.output/'compare_akv_modes.py')
    observed=[Path(__file__),module,other,native,archive]+paths+sorted(snapshot.glob('*.py'))
    before={str(p):digest(p) for p in observed}
    report=dict(status='running',archive_sha256=digest(archive),input_reports=[str(p) for p in paths],
        source_sha256=before,holes=[])
    started=time.monotonic()
    def save():
        report['seconds']=time.monotonic()-started
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    save()
    for left,right in zip(reports[0]['horizons'],reports[1]['horizons']):
        index=left['hole_index']
        trial=paths[0].parent/f'hole-{index}.native-trial.json'
        if digest(trial)!=left['native_trial_sha256']:raise ValueError('changed surface coefficients')
        surface=json.loads(trial.read_text());surface['center']=left['center']
        result,arrays=mode_audit(akv,surface,lambda x:akv.physical_geometry_from_conformal(sampler.conformal(x)),
            [left['akv'],right['akv']],test_lmax=args.test_lmax,ntheta=args.ntheta,
            nphi=args.nphi,critical_seeds=args.critical_seeds)
        result['hole_index']=index;report['holes'].append(result)
        np.savez_compressed(args.output/f'hole-{index}.npz',**arrays)
        save();print(json.dumps(dict(hole=index,pairs=result['pairs'],
            residuals=[c['weak_residual_B_dual'] for c in result['candidates']])),flush=True)
    report['source_changes']={p:digest(p) for p,h in before.items() if digest(p)!=h}
    report['status']='complete' if not report['source_changes'] else 'source_changed'
    save()


if __name__=='__main__':main()
