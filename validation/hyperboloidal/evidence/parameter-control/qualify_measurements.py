"""Hash-bound two-hole angular/grid sensitivity receipt; no error-bound claim."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--independent',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args();base=Path(__file__).resolve().parent
paths={name:base/relative/'horizons.json' for name,relative in {
 'initial':'fine-baseline-l32-n40-accepted','angular':'fine-angular-l36-n48-01',
 'grid':'middle-angular-l32-n40-01'}.items()}
reports={k:json.loads(p.read_text()) for k,p in paths.items()}
for key,r in reports.items():
 assert len(r['horizons'])==2 and {h['hole_index'] for h in r['horizons']}=={0,1}
 assert all(h['found'] and h['complete_surface'] and h['expansion_rms']<=r['options']['expansion_tolerance'] for h in r['horizons']),key
 assert not r['source_changes'],key
 assert r['options']['expansion_tolerance']==1e-8 and r['options']['mass_tolerance']==1e-10
assert reports['initial']['archive_sha256']==reports['angular']['archive_sha256']
keys=('lmax','ntheta','iterations','seconds','maximum_samples','flow_alpha','expansion_tolerance','mass_tolerance','radius_factor')
assert all(reports['initial']['options'][k]==reports['grid']['options'][k] for k in keys)
massnorm=1/6
def values(r):
 hs=sorted(r['horizons'],key=lambda h:h['hole_index'])
 m=np.array([h['mass'] for h in hs]);s=np.array([h['spin'] for h in hs]);return m,s/m[:,None]**2
m0,s0=values(reports['initial']);ma,sa=values(reports['angular']);mg,sg=values(reports['grid'])
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
independent=json.loads(args.independent.read_text())
if independent.get('qualified') is not True:
 raise ValueError('independent weighted-surface observer did not qualify')
receipt=dict(qualified=True,initial_archive_sha256=reports['initial']['archive_sha256'],
 initial_horizons_sha256=digest(paths['initial']),initial_horizons=str(paths['initial'].resolve()),
 finder_settings={k:reports['initial']['options'][k] for k in keys},mass_normalization=massnorm,
 spin_normalization='S/M_H^2',angular_mass_relative_linf=float(max(abs(ma-m0))/massnorm),
 angular_spin_vector_linf=float(np.max(abs(sa-s0))),grid_mass_relative_linf=float(max(abs(mg-m0))/massnorm),
 grid_spin_vector_linf=float(np.max(abs(sg-s0))),angular_mass_absolute_difference=(ma-m0).tolist(),
 grid_mass_absolute_difference=(mg-m0).tolist(),angular_spin_vector_difference=(sa-s0).tolist(),
 grid_spin_vector_difference=(sg-s0).tolist(),references={k:dict(path=str(p.resolve()),sha256=digest(p)) for k,p in paths.items()},
 independent_observer=dict(path=str(args.independent.resolve()),sha256=digest(args.independent)),
 caveat='Matched finite-resolution differences are measured sensitivities, not rigorous error bounds. Spins use coordinate rotations about the fixed puncture centers, not approximate Killing vectors. Both holes measured independently; no averaging or symmetry assumption.')
# Link the separately computed observer; a missing/false success flag is an
# explicit rejection rather than an assumed pass.
receipt['operational_tolerance_floor']=10*max(receipt[k] for k in ('angular_mass_relative_linf','angular_spin_vector_linf','grid_mass_relative_linf','grid_spin_vector_linf'))
if args.output.exists():raise FileExistsError(args.output)
args.output.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
