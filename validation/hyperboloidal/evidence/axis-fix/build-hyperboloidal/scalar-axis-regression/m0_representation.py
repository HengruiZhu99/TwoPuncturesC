"""Frozen-state scalar m0 re-expression only; no PDE solve or field repair."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_binary_solver import operator_data
from hyperboloidal_curved import CurvedCTTOperator
from hyperboloidal_prolate import ProlatePunctureGrid


def run(archive,out):
    out.mkdir(parents=True,exist_ok=False)
    sampler=BinaryCTTSampler.from_archive(archive)
    g=sampler.core;config=dict(sampler.archive_config['core'])
    assert g.constrained_low_modes
    config['constrained_low_modes']=False
    old=ProlatePunctureGrid(g.b,**config)
    num=np.zeros(g.coefficient_shape);num[:,:,0]=sampler.core_coefficients[:,:,0,0]
    xi=(1+g.t)/(1-g.t);D=xi[:,None]**2-g.eta[None,:]**2
    nodal=np.zeros_like(num);nodal[:,:,0]=num[:,:,0]/D
    nodal_error=float(np.max(abs(g.evaluate(num)-old.evaluate(nodal))))
    points=np.r_[np.array([[g.b-.0083,0,0]]),np.column_stack((np.linspace(g.b-.025,g.b-.001,25),np.zeros((25,2))))]
    original=sampler.conformal(points,patch='core');free=sampler.core_free_data.sample(points)
    njet=g.sample(num,points);ojet=old.sample(nodal,points)
    value=np.column_stack((original['phi'],original['W']))
    grad=np.concatenate((original['grad_phi'][:,None],original['grad_W']),axis=1)
    hess=np.concatenate((original['hess_phi'][:,None],original['hess_W']),axis=1)
    op=CurvedCTTOperator(operator_data(free));H,_=op.physical_constraints(op.residual(value,grad,hess),value[:,0])
    dv=ojet['values']-njet['values'];dg=ojet['gradient']-njet['gradient'];dh=ojet['hessian']-njet['hessian']
    value[:,0]+=dv;grad[:,0]+=dg;hess[:,0]+=dh
    Hr,_=op.physical_constraints(op.residual(value,grad,hess),value[:,0])
    report=dict(status='frozen-state-representation-control-not-a-solution',archive=str(archive),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),configuration=sampler.archive_config,
        operation='Only scalar m0: interpolate numerator/D as the legacy coefficient. Other scalar modes, vector fields, analytic baselines and prescribed free data unchanged. Physical field changes off grid by interpolation error; exact original nodal m0 values are preserved.',
        nodal_scalar_m0_value_difference_linf=nodal_error,
        peak_xyz=points[0].tolist(),peak_original_H=float(H[0]),peak_reexpressed_H=float(Hr[0]),
        peak_delta_phi=float(dv[0]),peak_delta_gradient=dg[0].tolist(),peak_delta_hessian=dh[0].tolist(),
        rod_original_H_linf=float(np.max(abs(H))),rod_reexpressed_H_linf=float(np.max(abs(Hr))),
        qualification='No Newton iteration or PDE correction. This isolates representational interpolation burden; it cannot establish that a mixed scalar/vector basis would yield an accepted nonlinear solution.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in [Path(__file__).resolve(),ROOT/'python/hyperboloidal_prolate.py',ROOT/'python/hyperboloidal_binary_sampler.py']})
    np.savez_compressed(out/'profiles.npz',points=points,original_H=H,reexpressed_H=Hr,delta_phi=dv,delta_gradient=dg,delta_hessian=dh)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.archive,a.output)
