"""Postprocess the one existing RHS pair; no resampling and no evolution."""
from pathlib import Path
import hashlib,json
import numpy as np
root=Path(__file__).resolve().parent;run=root/'run'
read=lambda name,width:np.fromfile(run/name).reshape(-1,width)
xyz=read('coordinates.bin',3);sx=read('surface-coordinates.bin',3);meta=read('metadata.bin',5)
a=read('native-fields.bin',31);b=read('solved-fields.bin',31)
asurf=read('native-boundary.bin',31);bsurf=read('solved-boundary.bin',31)
ar=read('native-rhs.bin',31);nbr=read('solved-rhs.bin',31)
result=json.loads((run/'result.json').read_text());context=json.loads((root/'context.json').read_text())
n=result['topology']['n'];nblocks=result['topology']['cartesian_leaf_blocks']+result['topology']['shell_blocks'];nn=nblocks*n**3
ordinal=np.arange(nn);block=ordinal//(n**3);i=ordinal%n;j=(ordinal//n)%n;k=(ordinal//(n*n))%n
assert np.array_equal(block,meta[:nn,0].astype(int)) and np.array_equal(i,meta[:nn,3].astype(int))
face=meta[:nn,1];layer=meta[:nn,2];shell=face>=0;core=~shell
maxlayer=int(meta[:,2].max());low=i<2;high=i>=n-2
angular=(j<2)|(j>=n-2)|(k<2)|(k>=n-2)
masks={
 'shell_internal_radial_interfaces_two_rows':shell & ((low&(layer>0))|(high&(layer<maxlayer))),
 'shell_angular_interfaces_two_rows':shell & angular,
 'cartesian_block_boundaries_two_rows':core&(low|high|angular),
 'core_shell_overlap_spherical_band':(meta[:nn,4]>=.08)&(meta[:nn,4]<=.10),
 'outermost_six_radial_donors':shell&(layer==maxlayer)&(i>=6),
}
fieldnames=['chi','gt_xx','gt_xy','gt_xz','gt_yy','gt_yz','gt_zz','A_xx','A_xy','A_xz','A_yy','A_yz','A_zz','K','Theta','Lambda_x','Lambda_y','Lambda_z','alpha','B_x','B_y','B_z','beta_x','beta_y','beta_z','D_x','D_y','D_z','J_x','J_y','J_z']
interfaces={}
for name,mask in masks.items():
    rr=nbr[:nn][mask];dr=rr-ar[:nn][mask]
    maxima=np.max(abs(dr),axis=0);worst=int(maxima.argmax())
    interfaces[name]=dict(points=int(mask.sum()),finite=bool(np.isfinite(rr).all()),rhs_candidate_linf=float(abs(rr).max()),rhs_difference_linf=float(abs(dr).max()),rhs_difference_rms=float(np.sqrt(np.mean(dr*dr))),worst_difference_field=fieldnames[worst],rhs_difference_max_by_field=dict(zip(fieldnames,maxima.tolist())))
outer=np.linalg.norm(xyz,axis=1)>=.6
surfmat=read('solved-boundary-materialized.bin',31)
diag=read('solved-boundary-diagnostics.bin',12);ndiag=read('native-boundary-diagnostics.bin',12)
truegauge=dict(
 all_volume_shift_bytes_identical=bool(np.array_equal(a[:,22:25],b[:,22:25])),
 outer_lapse_bytes_identical=bool(np.array_equal(a[outer,18],b[outer,18])),
 outer_lapse_difference_linf=float(np.max(abs(a[outer,18]-b[outer,18]))),
 surface_lapse_shift_bytes_identical=bool(np.array_equal(asurf[:,[18,22,23,24]],bsurf[:,[18,22,23,24]])),
 D_minus_Lambda_initial_linf=float(np.max(abs(b[:,25:28]-b[:,15:18]))),
 surface_materialization_max_change=float(np.max(abs(surfmat-bsurf))),
 surface_materialization_shift_max_change=float(np.max(abs(surfmat[:,22:25]-bsurf[:,22:25]))),
 shift_normal_derivative_correction_linf=float(diag[:,11].max()),
 native_shift_normal_derivative_correction_linf=float(ndiag[:,11].max()),
 minimum_exported_chi=float(b[:,0].min()),
 minimum_exported_alpha=float((b[:,18]+(1+np.sum(xyz*xyz,axis=1))/2).min()),
)
provenance=json.loads((run/'build-provenance.json').read_text())
cache=root/'source_snapshot/build-hyperboloidal/hispid-bridge'
# The frozen source+compiler identity selects the actual bridge loaded by provider.
bridge_names=['src/hyperboloidal_hispid_bridge.cpp','src/HiSpID_geometry_kernels.hpp','src/HiSpID_geometry_types.hpp','src/HiSpID_jets.hpp','src/HiSpID_trumpet.hpp','include/HiSpID.h']
bridge_hashes={p:context['source_snapshot_sha256'][p] for p in bridge_names}
identity=hashlib.sha256(json.dumps([bridge_hashes,'c++'],sort_keys=True).encode()).hexdigest()[:16]
library=cache/f'libhispid-hyperboloidal-{identity}.so'
assert library.exists()
report=dict(status='completed-diagnostic-only',qualification=context['qualification'],
 source_archive_sha256=context['solution_sha256'],elapsed_seconds=result['seconds'],topology=result['topology'],
 compatibility=result['metrics'],gauge_checks=truegauge,interface_adjacent_rhs=interfaces,
 interface_qualification='Actual production interpolation, angular/mixed derivatives, and adjacent volume rows were exercised in the two shared CPU RHS calls. These are interface-adjacent RHS magnitudes and differences from a physically distinct Schwarzschild baseline, NOT interpolation errors or constraint accuracy. Nominal cells only; two-cell bands defined from exact block enumeration. Evolved-overlap points remain included in the original full-volume report.',
 scope='Frozen current exporter and archive-defined legacy basis; precollapsed core lapse, exactly native outer lapse/shift; CPU shared operator only, no resident device/MPI, no timestep, no stability/convergence claim. KO=.1 is the current core/transition dissipation taper, not added surface KO.',
 python_snapshot_hashes=context['source_snapshot_sha256'],native_build_provenance=provenance,
 hispid_bridge_library=str(library),hispid_bridge_library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),hispid_bridge_identity=identity,
 frozen_source_unchanged=all(hashlib.sha256((root/'source_snapshot'/p).read_bytes()).hexdigest()==sha for p,sha in context['source_snapshot_sha256'].items()))
(root/'diagnostic-summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(compatibility=report['compatibility'],gauge_checks=truegauge,interfaces={k:{kk:vv for kk,vv in v.items() if kk!='rhs_difference_max_by_field'} for k,v in interfaces.items()},bridge_sha=report['hispid_bridge_library_sha256']),indent=2))
