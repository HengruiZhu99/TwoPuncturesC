"""Feed independently solved radial CTT data into current evolution kernels.

This audits continuum radial compatibility at/near scri. It does not construct
the 3D surface, adjacent volume rows, interface interpolation, dissipation, or
an evolution timestep. All solved normal derivatives remain unprojected.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import numpy as np
from hyperboloidal_reference import SchwarzschildReference, NATIVE_ROOT
import hyperboloidal_reference

KOKKOS_SOURCE = Path('/Users/hz0693/research/hyperboloidal/kokkos')
KOKKOS_BUILD = Path('/Users/hz0693/.codex/worktrees/spherical-gauge-optimization/hyperboloidal/build-spherical-v26')
FIELDS = ['chi','gr','gt','Ar','At','K','Theta','Lambda','alpha','beta','B','D']
DEFINITIONS = ['HYPERBOLIC_CONFIGURED_FORMULATION','HYPERBOLIC_SMOOTH_GAUGE_BLEND',
    'HYPERBOLIC_INNER_TELEGRAPHER','HYPERBOLIC_DIRECT_OUTER','HYPERBOLIC_RESTORE_INNER_DAMPING',
    'HYPERBOLIC_SHORT_INNER_GAUGE','HYPERBOLIC_BROAD_SMOOTH_A','HYPERBOLIC_NORMALIZED_INNER_SHIFT']


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_probe(destination, root=NATIVE_ROOT, kokkos_source=KOKKOS_SOURCE, kokkos_build=KOKKOS_BUILD,
                source_file=None, compiler='c++', extra_includes=()):
    root,kokkos_source,kokkos_build=map(Path,(root,kokkos_source,kokkos_build))
    source=Path(source_file) if source_file is not None else Path(__file__).with_name('export_evolution_scri.cpp')
    includes=[root/'src',kokkos_build,kokkos_build/'kokkos']+list(map(Path,extra_includes))
    for component in ('core','containers','algorithms','simd'):
        includes += [kokkos_build/'kokkos'/component/'src',kokkos_source/component/'src']
    includes += [kokkos_source/'tpls/desul/include',kokkos_source/'tpls/mdspan/include']
    library=kokkos_build/'kokkos/core/src/libkokkoscore.a'
    command=[compiler,'-std=c++17','-O2','-ffp-contract=off']
    command += ['-D'+name+'=1' for name in DEFINITIONS]
    command += ['-I'+str(path) for path in includes]
    command += [str(source),str(library),'-o',str(destination)]
    subprocess.run(command,check=True,capture_output=True,text=True)
    # Actual local quoted-header dependency closure, including the production
    # headers rather than a copied or historical equation implementation.
    pending=[source]; dependencies={}
    while pending:
        path=pending.pop().resolve()
        if str(path) in dependencies:continue
        dependencies[str(path)]=_hash(path)
        for name in re.findall(r'^\s*#include\s+"([^"]+)"',path.read_text(),re.M):
            candidates=[path.parent/name]+[include/name for include in includes]
            found=next((candidate for candidate in candidates if candidate.is_file()),None)
            if found is not None:pending.append(found)
    return dict(command=command,dependencies=dependencies,
        production_git_head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        kokkos_library_sha256=_hash(library),
        kokkos_config_sha256=_hash(kokkos_build/'kokkos/KokkosCore_config.h'),
        binary_sha256=_hash(destination))


def evolution_jets(solution, reference, radii):
    """Convert solved phi/q jets; only gauge and prescribed K come from oracle."""
    r=np.asarray(radii,dtype=float)
    if np.any(r<reference.compact_end) or np.any(r>1):
        raise ValueError('this boundary audit uses only the exact outer CMC plateau')
    f=solution.evaluate(r) if hasattr(solution,'evaluate') else solution(r)
    phi,dp,ddp,q,dq,ddq=(np.asarray(f[key]) for key in ('phi','dphi','ddphi','q','dq','ddq'))
    ref=reference.sample(r)
    o,op,opp=(ref[key] for key in ('omega','domega','ddomega'))
    chi=phi**-4; chip=-4*phi**-5*dp; chipp=20*phi**-6*dp*dp-4*phi**-5*ddp
    factor=o*o*phi**-6
    factorp=2*o*op*phi**-6-6*o*o*phi**-7*dp
    factorpp=(2*(op*op+o*opp)*phi**-6-24*o*op*phi**-7*dp
              +42*o*o*phi**-8*dp*dp-6*o*o*phi**-7*ddp)
    A=factor*q;Ap=factorp*q+factor*dq;App=factorpp*q+2*factorp*dq+factor*ddq
    # Current reference gauge is stationary in this outer plateau. Derive its
    # jets from the independent map; never overwrite solved geometry derivatives.
    y=ref['y'];yp=(ref['dw']-y)/r;ypp=(ref['ddw']-2*yp)/r
    F=np.sqrt(1+y*y-2*reference.mass*y**3)
    Fp=(y-3*reference.mass*y*y)*yp/F
    Fpp=((1-6*reference.mass*y)*yp*yp+(y-3*reference.mass*y*y)*ypp)/F-Fp*Fp/F
    g,gp,gpp=(ref[key] for key in ('phi','dphi','ddphi'))
    Z=2*g*gp*F+g*g*Fp
    alpha=r*g*g*F;alphap=g*g*F+r*Z
    alphapp=2*Z+r*(2*(gp*gp+g*gpp)*F+4*g*gp*Fp+g*g*Fpp)
    Q=np.zeros((len(r),12));D=np.zeros_like(Q);DD=np.zeros_like(Q)
    Q[:,0]=chi;D[:,0]=chip;DD[:,0]=chipp
    Q[:,1:3]=1
    Q[:,3]=A;D[:,3]=Ap;DD[:,3]=App
    Q[:,4]=-.5*A;D[:,4]=-.5*Ap;DD[:,4]=-.5*App
    Q[:,5]=ref['K'];D[:,5]=ref['dK']
    Q[:,8]=alpha;D[:,8]=alphap;DD[:,8]=alphapp
    Q[:,9]=-r;D[:,9]=-1
    return Q,D,DD


def evaluate_probe(binary,radii,Q,D,DD):
    rows=np.column_stack([radii,Q,D,DD])
    text='\n'.join(' '.join(format(value,'.17g') for value in row) for row in rows)
    result=subprocess.run([str(binary)],input=text,text=True,capture_output=True,check=True)
    return [json.loads(line) for line in result.stdout.splitlines()]


class _Exact:
    def __init__(self,reference):self.reference=reference
    def evaluate(self,r):
        data=self.reference.sample(r)
        # Exact q vanishes throughout this plateau, including its derivatives.
        data['dq']=np.zeros_like(r);data['ddq']=np.zeros_like(r)
        return data


def audit_solution(solution,reference,binary):
    radii=np.array([.97,.983,.995,.999,1.])
    Q,D,DD=evolution_jets(solution,reference,radii)
    rows=evaluate_probe(binary,radii,Q,D,DD)
    end=rows[-1]
    # Independent one-sided differentiation of the actual production pole.
    # This is a local jet/Taylor check, not a discretization of the real grid.
    normal_checks=[]
    for step in (2e-4,1e-4):
        offsets=-step*np.arange(5)
        qq=Q[-1]+offsets[:,None]*D[-1]+.5*offsets[:,None]**2*DD[-1]
        dd=D[-1]+offsets[:,None]*DD[-1]
        ddd=np.broadcast_to(DD[-1],qq.shape)
        pole=np.array([row['pole'] for row in evaluate_probe(binary,1+offsets,qq,dd,ddd)])
        normal=np.array([25,-48,36,-16,3])@pole/(12*step)
        normal_checks.append(dict(step=step,max_normal_difference=float(np.max(abs(normal-np.array(end['normal_pole']))))))
    return dict(rows=rows,normal_derivative_checks=normal_checks,
        max_endpoint_pole=float(np.max(np.abs(end['pole']))),
        max_endpoint_trace=float(np.max(np.abs(end['traces']))),
        max_endpoint_rate=float(np.max(np.abs(end['scri_rate']))),
        max_unpenalized_limit=float(np.max(np.abs(end['unpenalized_limit']))),
        clock_defect=end['clock_defect'],algebraic_D_defect=end['algebraic_D_defect'],
        differential_D_defect=end['differential_D_defect'],
        solved_endpoint_geometry=dict(chi=float(Q[-1,0]),dchi=float(D[-1,0]),ddchi=float(DD[-1,0])),
        qualification='Continuum spherical radial compatibility and local AD/finite-difference pole check only. No production mesh, interface, angular disturbance, dissipation, RK step, or time evolution is tested.')


def main():
    from hyperboloidal_radial import RadialProblem
    import hyperboloidal_radial
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodes',type=int,default=30)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native-root',type=Path,default=NATIVE_ROOT)
    parser.add_argument('--kokkos-source',type=Path,default=KOKKOS_SOURCE)
    parser.add_argument('--kokkos-build',type=Path,default=KOKKOS_BUILD)
    args=parser.parse_args()
    reference=SchwarzschildReference()
    solution=RadialProblem(reference,args.nodes).solve('simple')
    if not solution.converged:raise RuntimeError('radial nonlinear solve did not converge')
    with tempfile.TemporaryDirectory(prefix='evolution-scri-audit-') as directory:
        binary=Path(directory)/'probe'
        provenance=build_probe(binary,args.native_root,args.kokkos_source,args.kokkos_build)
        report=dict(fields=FIELDS,probe_policy=dict(penalty_spacing=1.,penalty_scale=1.,
            note='Unit penalty normalization for compatibility only; not the production mesh spacing. Unpenalized limit reported separately.'),
            gauge=dict(shift_speed_policy='constant',outer_lapse_damping=.25,
            compact_slicing_end=.97),provenance=provenance,radial=solution.diagnostics(),
            exact_control=audit_solution(_Exact(reference),reference,binary),
            solved=audit_solution(solution,reference,binary))
        report['input_provenance']={Path(path).name:_hash(path) for path in
            (hyperboloidal_reference.__file__,hyperboloidal_radial.__file__,__file__)}
        report['radial_solution']=dict(nodes_per_block=args.nodes,guess='simple',
            breaks=list(solution.problem.breaks),r=solution.problem.r.tolist(),
            u=solution.u.tolist(),v=solution.v.tolist(),iterations=solution.iterations)
        Q,D,DD=evolution_jets(_Exact(reference),reference,np.array([1.]))
        D[0,0]+=1e-3
        D[0,8]+=1e-3
        report['negative_control']=dict(perturbation='dchi += 1e-3; dalpha += 1e-3',
            result=evaluate_probe(binary,np.array([1.]),Q,D,DD)[0])
        exact=report['exact_control']
        if max(exact[key] for key in ('max_endpoint_pole','max_endpoint_trace','max_endpoint_rate'))>1e-9:
            raise AssertionError('exact production scri control failed')
        if max(item['max_normal_difference'] for item in exact['normal_derivative_checks'])>1e-7:
            raise AssertionError('production AD pole derivative does not match finite differences')
        negative=report['negative_control']['result']
        if np.max(np.abs(negative['traces']))<1e-4 or abs(negative['clock_defect'])<1e-5:
            raise AssertionError('regularity/clock negative control was not detected')
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:report['solved'][key] for key in ('max_endpoint_pole','max_endpoint_trace',
        'max_endpoint_rate','clock_defect','algebraic_D_defect','differential_D_defect')},indent=2))


if __name__=='__main__':main()
