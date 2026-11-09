"""Bounded physical/constraint comparison of the optimized correction solve.

Uses the independent Cartesian ADM observer and two stencil spacings. Large
unweighted modal coefficients are recorded, never used as a proxy for fields.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np

from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved_verify import cartesian_adm_constraints
from validate_binary import physical_points
from benchmark_cpu import differences


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    old,new=(np.load(p,allow_pickle=False) for p in (args.baseline,args.candidate))
    config=json.loads(str(new['configuration'].item()))
    if config!=json.loads(str(old['configuration'].item())):raise ValueError('configuration changed')
    problem=build_binary_problem(config,sampling_only=True)
    samplers=[BinaryCTTSampler(problem,a['solution'],blend_radii=config['sampling']['blend_radii']) for a in (old,new)]
    points,labels=physical_points(samplers[0])
    # Ordinary axis and near-axis directions at both interior and outer core
    # radii; asymmetric offsets include the sine modes whose coefficients are
    # poorly conditioned where the physical basis vanishes.
    axis=np.array([[x,r,.37*r] for x in (-.51,-.31,-.09,.09,.31,.51)
                   for r in (0.,1e-6,1e-4,1e-2)])
    points=np.concatenate((points,axis));labels=np.concatenate((labels,np.repeat('axis',len(axis))))
    n=np.array([[1.,2.,3.],[-2.,1.,3.],[3.,-2.,1.]])
    n/=np.linalg.norm(n,axis=1)[:,None]
    surface=n.copy()
    outputs=[]; fields=[]; scri=[]
    for mode,sampler in zip(('numpy','cpp'),samplers):
        os.environ['HYPERBOLOIDAL_BACKEND']=mode
        f=sampler.physical(points,first_derivatives=(mode=='cpp'));fields.append(f)
        scri.append(sampler.conformal(surface))
        distances=np.min([np.linalg.norm(points-hole['center'],axis=1) for hole in sampler.free_data.punctures],axis=0)
        scale=np.minimum(1.,np.minimum(distances,1-np.linalg.norm(points,axis=1))/.01)
        rows=[]
        for step in (2e-4,1e-4):
            rows.append(cartesian_adm_constraints(
                lambda x:sampler.physical(x,first_derivatives=(mode=='cpp')),points,step*scale))
        outputs.append(rows)
    report=dict(configuration_equal=True,points=len(points),
        coefficients={k:differences(old[k],new[k]) for k in ('core_coefficients','shell_coefficients')},
        fields={k:differences(fields[0][k],fields[1][k]) for k in fields[0]},
        scri={k:differences(scri[0][k],scri[1][k]) for k in ('phi','grad_phi','hess_phi','W','grad_W','Ahat')},
        constraints={},regions={})
    saved=dict(points=points,labels=labels)
    for key in ('H','M_covector','M_norm'):
        # Observer calls its covector M; support the explicit published key.
        name='M' if key=='M_covector' else key
        x,y=np.array([o[name] for o in outputs[0]]),np.array([o[name] for o in outputs[1]])
        saved['old_'+key]=x;saved['new_'+key]=y
        report['constraints'][key]=dict(difference=differences(x[-1],y[-1]),
            old_linf=float(np.max(abs(x[-1]))),new_linf=float(np.max(abs(y[-1]))),
            old_observer_halving=float(np.max(abs(x[0]-x[1]))),
            new_observer_halving=float(np.max(abs(y[0]-y[1]))))
        for region in dict.fromkeys(labels):
            mask=labels==region
            report['regions'].setdefault(region,{})[key]=differences(x[-1][mask],y[-1][mask])
    np.savez_compressed(args.output/'fields.npz',**saved)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='regions'},indent=2))


if __name__=='__main__':main()
