"""Bounded fixed-state fine-grid CPU/reference comparison, not an evolution."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import hyperboloidal_cpu as cpu
from hyperboloidal_binary_solver import build_binary_problem
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_hispid import HiSpIDHyperboloidalFreeData


def differences(a,b):
    a,b=np.asarray(a),np.asarray(b)
    delta=np.max(np.abs(a-b))
    return dict(max_absolute=float(delta),relative_linf=float(delta/max(np.max(np.abs(a)),1e-300)),
                relative_l2=float(np.linalg.norm((a-b).ravel())/max(np.linalg.norm(a.ravel()),1e-300)))


def timed(call,count=3):
    samples=[]
    for _ in range(count):
        start=time.perf_counter();value=call();samples.append(time.perf_counter()-start)
    return value,dict(samples=samples,median=float(np.median(samples)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--old-seed-library',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with np.load(args.archive) as data:
        config=json.loads(str(data['configuration'].item()));state=np.array(data['solution'])
    start=time.perf_counter();p=build_binary_problem(config);setup=time.perf_counter()-start
    rng=np.random.default_rng(781)
    direction=rng.normal(size=p.size)*1e-7
    report=dict(setup_seconds=setup,cpu=cpu.provenance(),threads=os.environ.get('OMP_NUM_THREADS'),timings={},parity={})
    results={}
    for backend in ('numpy','cpp'):
        os.environ['HYPERBOLOIDAL_BACKEND']=backend
        residual,fields=p.residual(state,return_fields=True)
        action,timing=timed(lambda:p.jvp(state,direction,fields=fields))
        results[backend]=(residual,action)
        report['timings'][backend+'_jvp']=timing
        report['timings'][backend+'_residual']=timed(lambda:p.residual(state))[1]
    for i,name in enumerate(('residual','jvp')):
        report['parity'][name]=differences(results['numpy'][i],results['cpp'][i])
        for j,part in enumerate(('core','shell')):
            x,y=(p.unpack(results[k][i])[j] for k in ('numpy','cpp'))
            for component in range(4):
                report['parity'][f'{name}_{part}_{component}']=differences(x[...,component],y[...,component])
    points=rng.normal(size=(1025,3));points*=rng.uniform(.002,.02,(1025,1))/np.linalg.norm(points,axis=1)[:,None]
    points+=p.free_data.punctures[0]['center']
    old=HiSpIDHyperboloidalFreeData(holes=p.free_data.holes,reference=p.free_data.reference,
        orbital_source='by-curved',orbital_momenta=p.free_data.orbital_momenta,
        library=args.old_seed_library,**config.get('free_data',{}))
    olddata,report['timings']['old_seed']=timed(lambda:old.sample(points))
    newdata,report['timings']['new_seed']=timed(lambda:p.free_data.sample(points))
    report['seed_parity']={k:differences(olddata[k],v) for k,v in newdata.items() if isinstance(v,np.ndarray)}
    sampler=BinaryCTTSampler(p,state,blend_radii=config['sampling']['blend_radii'],cache_entries=0)
    full,report['timings']['physical_full']=timed(lambda:sampler.physical(points,first_derivatives=False))
    first,report['timings']['physical_first']=timed(lambda:sampler.physical(points))
    report['physical_parity']={k:differences(full[k],v) for k,v in first.items()}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
