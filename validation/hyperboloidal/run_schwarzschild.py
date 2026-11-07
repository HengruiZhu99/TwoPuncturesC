"""Bounded full-domain, all-m Schwarzschild recovery and refinement study."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import scipy
import hyperboloidal_solver
import hyperboloidal_grid
import hyperboloidal_reference
from hyperboloidal_reference import SchwarzschildReference,source_provenance,NATIVE_ROOT
from hyperboloidal_grid import SphericalChebyshevGrid
from hyperboloidal_solver import FlatHyperboloidalCTT,Puncture,PunctureKrylov,SolveFailure


def simple_guess(problem):
    """No exact phi, q, v or analytic residual is consulted."""
    g=problem.grid;r=g.r
    z=np.zeros(problem.shape)
    scalar=(problem.outer[0,0]/np.sqrt(4*np.pi))+.75*(1-r*r)
    z[:,0,0]=np.sqrt(4*np.pi)*scalar
    # Smooth nonspherical perturbations in all three Cartesian vector fields.
    radial=r*r*(1-r*r)**2
    for component,mode in enumerate(((2,-2),(2,1),(2,2)),1):
        z[:,g.modes.index(mode),component]=.02*radial
    z[:,g.modes.index((2,-1)),0]=.003*radial
    if problem.outer_chart:z[problem.outer_rows,:,0]=0
    return z.ravel()


def run(output,library,levels=(20,30,36),lmax=2,native_root=NATIVE_ROOT):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    ref=SchwarzschildReference()
    backend=PunctureKrylov(library)
    report={'qualification':'full-domain conformally-flat four-field solver; no binary or curved-h qualification',
        'mass':ref.mass,'puncture_coefficient':ref.c,'isotropic_scale':ref.k,
        'slicing_shape':ref.shape,'source_hashes':source_provenance(native_root),
        'implementation_source_sha256':{Path(module.__file__).name:hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (hyperboloidal_solver,hyperboloidal_grid,hyperboloidal_reference)},
        'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'numpy_version':np.__version__,'scipy_version':scipy.__version__,
        'native_krylov_sha256':hashlib.sha256(Path(library).read_bytes()).hexdigest(),
        'newton_tolerance':1e-8,'stopping_criterion':'physical',
        'tolerance_note':'Native weighted stopping trials stalled at float64 derivative cancellation floors. Vacuum acceptance requires actual discrete physical H, covariant momentum, and unscaled boundary residuals all below 1e-8; native residuals and historical failures remain recorded. Independent off-grid gates are unchanged.',
        'levels':[]}
    bounds=[0,ref.r0,ref.r_omega,.83,.9,.94,.97,1]
    for n in levels:
        g=SphericalChebyshevGrid(bounds,n,lmax=lmax)
        p=FlatHyperboloidalCTT(g,ref.free_data(g.r),[Puncture(ref.c)],outer_chart=True)
        initial=simple_guess(p)
        prefix=output/f'n{n}-l{lmax}'
        start=time.monotonic()
        try:
            solution,history=p.solve(initial,tolerance=1e-8,max_newton=25,
                max_krylov=400,restart=70,linear_backend=backend,stopping='physical',
                monitor=lambda row:print(json.dumps({'n':n,**row}),flush=True))
        except SolveFailure as exc:
            np.savez_compressed(str(prefix)+'-failed.npz',r=g.r,initial=initial,solution=exc.state,
                bounds=bounds,n=n,lmax=lmax,outer_chart=True)
            Path(str(prefix)+'-failed.json').write_text(json.dumps(exc.history,indent=2)+'\n')
            raise
        np.savez_compressed(str(prefix)+'.npz',r=g.r,initial=initial,solution=solution,
            bounds=bounds,n=n,lmax=lmax,outer_chart=True)
        z=solution.reshape(p.shape);f=p.fields(solution);oracle=ref.sample(g.r)
        mask=g.r>0
        phi_error=float(np.max(np.abs(f['phi'][mask]/oracle['phi'][mask,None]-1)))
        q=np.einsum('ai,raij,aj->ra',g.directions,f['A'],g.directions)
        angular_phi=float(np.max(np.ptp(f['phi'][mask],axis=1)))
        angular_q=float(np.max(np.ptp(q[mask],axis=1)))
        row={'nodes_per_domain':n,'lmax':lmax,'unknowns':p.size,'seconds':time.monotonic()-start,
             'scaled_residual_linf':float(np.max(abs(p.residual(solution)))),
             'unscaled_residual_linf':float(np.max(abs(p.residual(solution,scaled=False)))),
             'phi_relative_error':phi_error,'q_absolute_error':float(np.max(abs(q[mask]-oracle['q'][mask,None]))),
             'angular_phi_spread':angular_phi,'angular_radial_A_spread':angular_q,'history':history}
        row.update(p.physical_residual_norms(solution))
        row['schwarzschild_mass_from_scri_coefficient']=float(8*z[-1,0,0]/np.sqrt(4*np.pi))
        report['levels'].append(row)
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--library',required=True)
    ap.add_argument('--output',required=True);ap.add_argument('--levels',default='20,30,36')
    ap.add_argument('--native-root',type=Path,default=NATIVE_ROOT)
    args=ap.parse_args()
    run(args.output,args.library,tuple(map(int,args.levels.split(','))),native_root=args.native_root)
