"""Frozen-state scalar Hamiltonian regression decomposition; no solve."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import operator_data
from hyperboloidal_curved import CurvedCTTOperator


def read(archive,points):
    sampler=BinaryCTTSampler.from_archive(archive)
    data=sampler.conformal(points,patch='core');free=sampler.core_free_data.sample(points)
    g=sampler.core;coeff=sampler.core_coefficients
    tau=g.focus_constraint_values(coeff,scaled=False)
    modal=[]
    peak=points[:1]
    for k,mode in enumerate(g.modes):
        c=np.zeros(g.coefficient_shape);c[:,:,k]=coeff[:,:,k,0]
        jets=g.sample(c,peak)
        lap=np.einsum('nij,nij->n',free['hinv'][:1],jets['hessian']-np.einsum('nkij,nk->nij',free['Gamma'][:1],jets['gradient']))
        modal.append(dict(mode=int(mode),u=float(jets['values'][0]),gradient=jets['gradient'][0].tolist(),
            hessian=jets['hessian'][0].tolist(),lap_u=float(lap[0])))
    op=CurvedCTTOperator(operator_data(free));v=np.column_stack((data['phi'],data['W']))
    grad=np.concatenate((data['grad_phi'][:,None],data['grad_W']),axis=1)
    hess=np.concatenate((data['hess_phi'][:,None],data['hess_W']),axis=1)
    residual,fields=op.residual(v,grad,hess,return_fields=True)
    H,M=op.physical_constraints(residual,data['phi'])
    lap0=op.geometry.laplacian(free['dphi0'],free['ddphi0'])
    lapu=op.geometry.laplacian(data['grad_phi']-free['dphi0'],data['hess_phi']-free['ddphi0'])
    p=data['phi'];o=free['omega'];fac=-8/p**5
    L=fields['A']-op.M
    terms=dict(laplacian_baseline=fac*o**2*lap0,laplacian_correction=fac*o**2*lapu,
        phi_hessian=fac*o**2*np.einsum('nij,nij->n',free['hinv'],data['hess_phi']),
        phi_connection=-fac*o**2*np.einsum('nij,nkij,nk->n',free['hinv'],free['Gamma'],data['grad_phi']),
        conformal_metric_curvature=o**2*free['R']/p**4,
        seed_square=-o**6*op.geometry.tensor_product(op.M,op.M)/p**12,
        seed_longitudinal_cross=-2*o**6*op.geometry.tensor_product(op.M,L)/p**12,
        longitudinal_square=-o**6*op.geometry.tensor_product(L,L)/p**12,
        compactification=fac*(-o*op.geometry.dot(free['domega'],data['grad_phi'])+
            (.75*op.geometry.dot(free['domega'],free['domega'])-.5*o*op.geometry.laplacian(free['domega'],free['ddomega']))*p),
        K_square=2*free['K']**2/3)
    metadata=dict(archive=str(archive),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),configuration=sampler.archive_config,
        raw_focus_tau_linf=float(np.max(abs(tau))) if len(tau) else None,focus_tau_metadata=g.focus_constraint_metadata,
        focus_tau_values=tau.tolist(),peak_scalar_modes=modal,
        peak=dict(phi=float(p[0]),u=float(data['u'][0]),grad_phi=data['grad_phi'][0].tolist(),hess_phi=data['hess_phi'][0].tolist(),
                  W=data['W'][0].tolist(),grad_W=data['grad_W'][0].tolist(),H=float(H[0]),
                  terms={name:float(value[0]) for name,value in terms.items()}))
    del sampler;gc.collect()
    return data,free,H,M,terms,metadata


def run(old,new,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=False)
    b=.20233727083953934
    points=np.r_[np.array([[b-.0083,0,0]]),np.column_stack((np.linspace(b-.025,b-.001,25),np.zeros((25,2))))]
    points=np.r_[points,np.array([[b-.0083,y,z]for y,z in [(1e-5,0),(.0001,0),(.0005,0),(0,.0001),(.0001,.0001)]])]
    a,fa,ha,ma,ta,ra=read(old,points);c,fc,hc,mc,tc,rc=read(new,points)
    equality={k:bool(np.array_equal(fa[k],fc[k]))for k in ('h','dh','ddh','R','omega','domega','ddomega','K','dK','M_up','divM','phi0','dphi0','ddphi0','W0','dW0','ddW0')}
    op=CurvedCTTOperator(operator_data(fc));hybrids={}
    for scalar,sd in [('old',a),('new',c)]:
        for vector,vd in [('old',a),('new',c)]:
            v=np.column_stack((sd['phi'],vd['W']));g=np.concatenate((sd['grad_phi'][:,None],vd['grad_W']),axis=1)
            h=np.concatenate((sd['hess_phi'][:,None],vd['hess_W']),axis=1)
            H,M=op.physical_constraints(op.residual(v,g,h),sd['phi'])
            hybrids[scalar+'_scalar_'+vector+'_vector']=H
    keys=['laplacian_baseline','laplacian_correction','conformal_metric_curvature','seed_square','seed_longitudinal_cross','longitudinal_square','compactification','K_square']
    check=max(np.max(abs(sum(ta[k]for k in keys)-ha)),np.max(abs(sum(tc[k]for k in keys)-hc)))
    report=dict(status='frozen-field-source-decomposition-not-new-solution',old=ra,new=rc,
        peak_xyz=points[0].tolist(),identical_free_fields=equality,term_reconstruction_linf=float(check),
        peak_hybrid_H={k:float(v[0])for k,v in hybrids.items()},
        peak_changes=dict(phi=float(c['phi'][0]-a['phi'][0]),u=float(c['u'][0]-a['u'][0]),
                         H=float(hc[0]-ha[0]),terms={k:float(tc[k][0]-ta[k][0])for k in ta}),
        qualification='All hybrid scalar/vector substitutions are diagnostic fields, not new constraint solutions. Exact same prescribed data checked. Scalar modal decomposition uses the represented scalar correction only. Physical H is algebraically reconstructed from sampled jets; independent ADM evidence is the previously archived axis audit.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [Path(__file__).resolve(),ROOT/'python/hyperboloidal_prolate.py',ROOT/'python/hyperboloidal_binary_sampler.py',ROOT/'python/hyperboloidal_curved.py']},elapsed_seconds=time.monotonic()-started)
    arrays=dict(points=points,old_H=ha,new_H=hc,old_M=ma,new_M=mc,old_phi=a['phi'],new_phi=c['phi'],old_u=a['u'],new_u=c['u'])
    arrays.update({'old_'+k:v for k,v in ta.items()});arrays.update({'new_'+k:v for k,v in tc.items()});arrays.update(hybrids)
    np.savez_compressed(out/'profiles.npz',**arrays)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k]for k in ['peak_xyz','peak_hybrid_H','peak_changes','term_reconstruction_linf','elapsed_seconds']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();run(args.old,args.new,args.output)
