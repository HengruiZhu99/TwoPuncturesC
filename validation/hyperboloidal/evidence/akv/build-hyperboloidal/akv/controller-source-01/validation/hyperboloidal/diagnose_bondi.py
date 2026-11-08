"""Recorded fixed-cut E/P/J and independent finite-radius Hawking checks.

No solve, parameter change, evolution, or global physical qualification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_bondi import scri_bondi_charges
from hyperboloidal_hawking import coordinate_sphere_hawking_mass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnose(archive, output, orders=(12,24,36), radii=(.97,.98,.99,.995)):
    started=time.monotonic();archive=Path(archive);output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[2]
    sources=[Path(__file__)]+sorted((root/'python').glob('hyperboloidal*.py'))
    hashes={str(p.relative_to(root)):digest(p) for p in sources}
    sampler=BinaryCTTSampler.from_archive(archive)
    rows=[];arrays={}
    for order in orders:
        row=scri_bondi_charges(sampler,order,return_samples=True)
        samples=row.pop('samples');rows.append(row)
        if order==orders[-1]:arrays.update({'scri_'+k:v for k,v in samples.items()})
    spheres=[]
    for radius in radii:
        values=[coordinate_sphere_hawking_mass(sampler,radius,order) for order in orders]
        spheres.append(dict(radius=float(radius),quadratures=values,
            energy_difference=float(values[-1]['hawking_mass']-rows[-1]['energy']),
            angular_quadrature_change=float(values[-1]['hawking_mass']-values[-2]['hawking_mass'])))
    changes={key:np.asarray(rows[-1][key])-np.asarray(rows[-2][key])
             for key in ('energy','momentum','angular_momentum','rest_mass')}
    changes={k:float(v) if v.ndim==0 else v.tolist() for k,v in changes.items()}
    report=dict(status='conditional-fixed-cut-bondi-diagnostic-no-calibration',
        archive=str(archive.resolve()),archive_sha256=digest(archive),
        configuration=sampler.archive_config,charges=rows,hawking_spheres=spheres,
        finest_quadrature_change=changes,
        uncertainty=dict(angular_quadrature='The reported changes measure quadrature sensitivity only; they are not total errors.',
            radial_limit='Finite-radius Hawking differences include physical asymptotic corrections and floating-point cancellation.',
            elliptic_discretization='Not bounded by this report; compare identically constructed archives at different resolutions.',
            frame='Fixed initial round cut, Cartesian origin and axes; no BMS/supertranslation or rest-frame adjustment.',
            regularity='Flat collar and chart checked at sampled angles/radii; smooth completion and vacuum constraints remain assumptions.'),
        control_targets=dict(current='Horizon MA=MB=1/6 and aligned dimensionless spins .7; asymptotic charges are monitors.',
            available=['E_B','P_B_x','P_B_y','P_B_z','J_B_x','J_B_y','J_B_z'],
            unavailable=['Bondi center of mass','eccentricity','post-junk horizon charges'],
            warning='Availability of a measurement does not imply independent control rank.'),
        source_sha256=hashes,source_changes={str(p.relative_to(root)):digest(p) for p in sources if digest(p)!=hashes[str(p.relative_to(root))]},
        seconds=time.monotonic()-started)
    np.savez_compressed(output/'profiles.npz',**arrays)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--orders',nargs='+',type=int,default=[12,24,36])
    parser.add_argument('--radii',nargs='+',type=float,default=[.97,.98,.99,.995])
    args=parser.parse_args()
    if len(args.orders)<2 or any(n<2 for n in args.orders):parser.error('at least two angular orders >=2 required')
    report=diagnose(args.archive,args.output,tuple(args.orders),tuple(args.radii))
    print(json.dumps(dict(charges=report['charges'][-1],quadrature_change=report['finest_quadrature_change'],
                          hawking=[dict(radius=r['radius'],mass=r['quadratures'][-1]['hawking_mass'],difference=r['energy_difference']) for r in report['hawking_spheres']],
                          seconds=report['seconds']),indent=2))
