"""Final calibrated-state receipt: hashes, independent observer, and sensitivities.

Reads completed measurements only; never starts a finder, CTT solve or evolution.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
for key in ('initial','angular','grid','independent','output'):
 p.add_argument('--'+key,required=True,type=Path)
p.add_argument('--target-mass',type=float,default=1/6)
p.add_argument('--target-spin',type=float,nargs=3,default=(0.,0.,.7))
p.add_argument('--tolerance',type=float,default=1e-5)
a=p.parse_args();paths={key:getattr(a,key).resolve() for key in ('initial','angular','grid','independent')}
r={key:json.loads(path.read_text()) for key,path in paths.items()};errors=[]
keys=('lmax','ntheta','iterations','seconds','maximum_samples','flow_alpha','expansion_tolerance','mass_tolerance','radius_factor')
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def physics_configuration(config):
 config=json.loads(json.dumps(config))
 for group,names in {'core':('radial_points','polar_points','mmax','azimuth_points'),
                     'shell':('radial_points','lmax')}.items():
  for name in names:config[group].pop(name,None)
 return config
for name in ('initial','angular','grid'):
 report=r[name];hs=report['horizons']
 if len(hs)!=2 or {h['hole_index'] for h in hs}!={0,1}:errors.append(name+': must measure both holes independently')
 if any(not h['found'] or not h['complete_surface'] or h['expansion_rms']>report['options']['expansion_tolerance'] for h in hs):errors.append(name+': finder acceptance failed')
 if report.get('source_changes'):errors.append(name+': source changed during measurement')
 if report['options']['expansion_tolerance']>1e-8:errors.append(name+': expansion tolerance was relaxed')
 if physics_configuration(report['configuration'])!=physics_configuration(r['initial']['configuration']):errors.append(name+': physical configuration/layer differs')
if r['initial']['archive_sha256']!=r['angular']['archive_sha256']:errors.append('angular comparison uses different geometry archive')
if any(r['initial']['options'][k]!=r['grid']['options'][k] for k in keys):errors.append('grid comparison finder settings differ')
if r['independent'].get('qualified') is not True:errors.append('independent surface observer did not qualify')
if r['independent'].get('archive_sha256')!=r['initial']['archive_sha256']:errors.append('independent observer archive mismatch')
def fields(report):
 hs=sorted(report['horizons'],key=lambda h:h['hole_index'])
 m=np.array([h['mass'] for h in hs],float);s=np.array([h['spin'] for h in hs],float)
 return m,s/m[:,None]**2
m0,s0=fields(r['initial']);ma,sa=fields(r['angular']);mg,sg=fields(r['grid'])
mass_error=float(np.max(abs(m0-a.target_mass))/a.target_mass)
spin_error=float(np.max(abs(s0-np.asarray(a.target_spin))))
sens=dict(angular_mass_relative_linf=float(np.max(abs(ma-m0))/a.target_mass),
 angular_spin_vector_linf=float(np.max(abs(sa-s0))),
 grid_mass_relative_linf=float(np.max(abs(mg-m0))/a.target_mass),
 grid_spin_vector_linf=float(np.max(abs(sg-s0))))
floor=10*max(sens.values())
if mass_error>a.tolerance or spin_error>a.tolerance:errors.append('final measured targets exceed declared tolerance')
if floor>a.tolerance:errors.append('declared tolerance is below ten times measured sensitivity')
receipt=dict(stage='final calibrated geometry',qualified=not errors,failures=errors,
 scope='Horizon measurements and targets only; full constraint/refinement qualification is separate.',
 archive_sha256=r['initial']['archive_sha256'],horizons_sha256=digest(paths['initial']),
 finder_settings={k:r['initial']['options'][k] for k in keys},
 mass_normalization=a.target_mass,spin_normalization='S/M_H^2',target_spin=a.target_spin,
 measured_masses=m0.tolist(),measured_spin_vectors=s0.tolist(),
 measured_mass_relative_error_linf=mass_error,measured_spin_vector_error_linf=spin_error,
 declared_control_tolerance=a.tolerance,operational_tolerance_floor=floor,**sens,
 references={key:dict(path=str(path),sha256=digest(path)) for key,path in paths.items()},
 qualification='Coordinate-rotation spin about fixed puncture centers only, not AKV or invariant spin. Finite-resolution differences are sensitivities, not rigorous error bounds. No symmetry averaging; no evolution or eccentricity validation.')
if a.output.exists():raise FileExistsError(a.output)
a.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print(json.dumps(receipt,indent=2))
