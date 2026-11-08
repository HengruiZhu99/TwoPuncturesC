"""Same-grid split comparison and frozen ABI2 free-geometry source audit."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.fft import dctn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--repository-root',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
ap.add_argument('--plots-only',action='store_true')
args=ap.parse_args();root=args.repository_root.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
names=['binary-scalar-window-01','binary-core-global-log-01']
archives=[root/'build-hyperboloidal'/n for n in names]
saved=[np.load(a/'independent-validation-01/profiles.npz') for a in archives]
scans=[np.load(a/'stratified-scan-01/profiles.npz') for a in archives]
meta=[json.loads((a/'report.json').read_text()) for a in archives]
validation=[json.loads((a/'independent-validation-01/report.json').read_text()) for a in archives]
states=[np.load(a/'solution.npz') for a in archives]
assert np.array_equal(saved[0]['physical_points'],saved[1]['physical_points'])
assert np.array_equal(scans[0]['scan_points'],scans[1]['scan_points'])
assert meta[0]['configuration']['core']==meta[1]['configuration']['core']
assert meta[0]['configuration']['shell']==meta[1]['configuration']['shell']
k=.10116863541976967;M0=meta[1]['configuration']['binary']['total_mass'];b=2*k
def distance(x):return np.minimum(np.linalg.norm(x-[b,0,0],axis=1),np.linalg.norm(x+[b,0,0],axis=1))
def transform(v):
    nt,ne=v.shape[:2];a=dctn(v[::-1,::-1],type=2,axes=(0,1))/(nt*ne);a[0]*=.5;a[:,0]*=.5;return a
report=dict(status='same-grid-representation-comparison-not-resolution-convergence',archives=[str(a) for a in archives],
    physical_normalization=dict(input_total_mass=M0,compact_scale=k,
        raw_statistics='All fixed/dense maxima, radial bins and source terms are UNSCALED physical code-unit quantities; M0^2 factors apply only to the physical-constraints figure.',
        radius='rho/(k*M0), original Cartesian coordinate distance; not proper or areal radius',
        Hamiltonian='M0^2*abs(H), H from physical gamma/K',
        momentum='M0^2*sqrt(gamma^ij*M_i*M_j), from physical gamma/K'),runs=[],tail_note='Meridional P-coefficient norms depend on the analytic split and mode factors; these are representation diagnostics, not physical error norms.')
for i,(a,state,profiles,scan,v) in enumerate(zip(archives,states,saved,scans,validation)):
    c=state['core_coefficients'];cc=transform(c);nt,ne=c.shape[:2]
    r=distance(scan['scan_points']);auto=scan['selected_by_automatic_composite'];H=abs(scan['selector_H']);mom=scan['selector_M_norm']
    ih=np.flatnonzero(auto)[np.argmax(H[auto])];im=np.flatnonzero(auto)[np.argmax(mom[auto])]
    row=dict(name=names[i],fixed_H_linf=float(np.max(abs(profiles['physical_H'][-1]))),fixed_Mnorm_linf=float(profiles['physical_M_norm'][-1].max()),
        dense_H_linf=float(H[ih]),dense_Mnorm_linf=float(mom[im]),
        dense_H_maximum=dict(point=scan['scan_points'][ih].tolist(),rho=float(r[ih])),
        dense_M_maximum=dict(point=scan['scan_points'][im].tolist(),rho=float(r[im])),
        above_m4_H_power_fraction=v['inner_angular_content']['H_relative_power_above_solved_mmax'],
        above_m4_M_covector_power_fraction=v['inner_angular_content']['M_relative_power_above_solved_mmax'],
        angular_probe_radii=v['inner_angular_content']['radii'],tails={},radial_bins=[])
    for label,axis,count in [('radial_last4',0,4),('polar_last4',1,4),('radial_last20pct',0,nt-int(.8*nt)),('polar_last20pct',1,ne-int(.8*ne))]:
        sl=[slice(None)]*4;sl[axis]=slice(-count,None);tail=cc[tuple(sl)]
        row['tails'][label]=dict(absolute_l2=np.sqrt(np.sum(tail*tail,axis=(0,1,2))).tolist(),
            relative_l2=(np.sqrt(np.sum(tail*tail,axis=(0,1,2)))/np.sqrt(np.sum(cc*cc,axis=(0,1,2)))).tolist())
    for lo,hi in ((0,.005),(.005,.012),(.012,.015),(.015,.04),(.04,.06),(.06,2)):
        mask=auto&(r>=lo-1e-14)&(r<hi-1e-14)
        if np.any(mask):row['radial_bins'].append(dict(bounds=[lo,hi],n=int(mask.sum()),H_linf=float(H[mask].max()),Mnorm_linf=float(mom[mask].max())))
    row['highest_H_points']=[dict(rho=float(r[j]),H=float(H[j]),xyz=scan['scan_points'][j].tolist()) for j in np.flatnonzero(auto)[np.argsort(-H[auto])[:16]]]
    report['runs'].append(row)
    np.savez_compressed(out/(names[i]+'-tails.npz'),radial_l2=np.sqrt(np.sum(cc*cc,axis=(1,2))),
        polar_l2=np.sqrt(np.sum(cc*cc,axis=(0,2))),mode_l2=np.sqrt(np.sum(cc*cc,axis=(0,1))))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
fig,axes=plt.subplots(1,2,figsize=(10.2,4.1),sharex=True,layout='constrained')
colors=['#b45b36','#146a9c'];labels=['Compact local log split','Global log in core; shell unchanged']
r=distance(saved[0]['physical_points']);inside=r<.075;rr=np.round(r,12)
for panel,(key,title,ylabel) in enumerate([('physical_H','Hamiltonian',r'$M_0^2\,|\mathcal{H}|$'),('physical_M_norm','Momentum',r'$M_0^2\sqrt{\gamma^{ij}\mathcal{M}_i\mathcal{M}_j}$')]):
    ax=axes[panel]
    for i,p in enumerate(saved):
        value=abs(p[key][-1])*M0*M0
        ax.scatter(r[inside]/(k*M0),value[inside],s=13,color=colors[i],alpha=.30)
        radial=np.unique(rr[inside]);envelope=np.array([value[(rr==v)&inside].max() for v in radial])
        ax.plot(radial/(k*M0),envelope,'o-',ms=3.5,lw=1.7,color=colors[i],label=labels[i])
    ax.axvspan(.005/(k*M0),.012/(k*M0),color='#888888',alpha=.10)
    ax.axvspan(.015/(k*M0),.04/(k*M0),color='#d3a04e',alpha=.16)
    ax.set(xscale='log',yscale='log',xlabel=r'Nearest puncture coordinate distance $\rho/(kM_0)$',ylabel=ylabel,title=title)
    ax.grid(alpha=.2,which='major')
axes[0].legend(fontsize=8,loc='lower right')
axes[0].text(.02,.97,'Gray: old local log cutoff\nGold: companion attenuation',transform=axes[0].transAxes,fontsize=8,va='top')
fig.suptitle('Same grid; M₀=1/3, k=0.101169 | core 40×52, |m|≤4; shell N36, ℓ≤8\nIndependent physical ADM constraints; lines are maxima over fixed probes at each radius',fontsize=10.5)
fig.savefig(out/'same-grid-physical-constraints.png');fig.savefig(out/'same-grid-physical-constraints.pdf');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9.2,3.5),layout='constrained')
for ax,ir in zip(axes,[0,1]):
    for i,v in enumerate(validation):
        power=np.asarray(v['inner_angular_content']['M_covector_power_by_abs_m'])[ir]
        ax.semilogy(np.arange(len(power)),power/power.sum(),'o-',ms=3,color=colors[i],label=labels[i])
    ax.axvspan(4.5,10.5,color='#c24c47',alpha=.08);ax.set(xlim=(-.3,10.3),ylim=(1e-7,1.2),xlabel=r'Azimuthal order $|m|$',ylabel='Momentum Fourier power fraction',title=fr'$\rho={validation[1]["inner_angular_content"]["radii"][ir]:.3f}$')
    ax.grid(alpha=.2)
axes[0].legend(fontsize=7.8,loc='lower left')
fig.suptitle('Independent 41-point rings: remaining near-hole momentum is mostly m=5,6',fontsize=11)
fig.savefig(out/'remaining-momentum-angular-power.png');fig.savefig(out/'remaining-momentum-angular-power.pdf');plt.close(fig)
if args.plots_only:sys.exit(0)

# Frozen native source sampling: never build against the live ABI3 work.
sys.path.insert(0,str(archives[1]/'source_snapshot'))
import hyperboloidal_hispid as hispid
for receipt in (root/'build-hyperboloidal/hispid-bridge').glob('*.json'):
    if json.loads(receipt.read_text())['sources']==meta[1]['bridge_source_sha256']:
        library=receipt.with_name('libhispid-hyperboloidal-'+receipt.stem+'.so');break
else:raise RuntimeError('No matching frozen native bridge')
hispid.build_bridge=lambda **kw:(library,meta[1]['bridge_source_sha256'])
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_curved import MetricGeometry
sampler=BinaryCTTSampler.from_archive(archives[1]/'solution.npz')
provider=sampler.core_free_data
scan=scans[1];near=distance(scan['scan_points'])<.065;points=scan['scan_points'][near]
free=provider.sample(points);field=sampler.conformal(points,patch='core')
rho=distance(points);closest=(np.linalg.norm(points-[b,0,0],axis=1)>np.linalg.norm(points+[b,0,0],axis=1)).astype(int)
centers=np.array([q['center'] for q in provider.punctures])
# The native provider may list the negative focus first; choose by its data.
closest=np.argmin(np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=2),axis=1)
zeta=np.clip((rho-.015)/.025,0,1);f=np.zeros_like(rho);f[zeta>=.99]=1
active=(zeta>.01)&(zeta<.99);f[active]=.5*(1+np.tanh(np.tan(np.pi*(zeta[active]-.5))))
frozen_dh=np.empty_like(free['dh']);frozen_ddh=np.empty_like(free['ddh']);reconstructed_h=np.empty_like(free['h'])
for hole in (0,1):
    ids=np.flatnonzero(closest==hole);x=points[ids]
    own=provider.isolated(x,hole);other=provider.isolated(x,1-hole)
    reconstructed_h[ids]=own['h']+f[ids,None,None]*(other['h']-np.eye(3))
    frozen_dh[ids]=own['dh']+f[ids,None,None,None]*other['dh']
    frozen_ddh[ids]=own['ddh']+f[ids,None,None,None,None]*other['ddh']
frozen_geometry=MetricGeometry(free['h'],frozen_dh,frozen_ddh)
full_geometry=MetricGeometry(free['h'],free['dh'],free['ddh'])
curvature_cut=free['omega']**2*(free['R']-frozen_geometry.R)/field['phi']**4
connection_cut=-8*free['omega']**2/field['phi']**5*(full_geometry.laplacian(field['grad_phi'],field['hess_phi'])-frozen_geometry.laplacian(field['grad_phi'],field['hess_phi']))
physical_H=scan['selector_H'][near]
source=dict(native_library=str(library),method='Derivative accounting only: retain exact h and attenuation value f, omit df/ddf in the companion metric jets, compare curvature and scalar-connection terms. These frozen jets are NOT alternative physical free data or a constraint solution.',
    metric_value_reconstruction_linf=float(np.max(abs(reconstructed_h-free['h']))),
    native_vs_reconstructed_R_linf=float(np.max(abs(free['R']-full_geometry.R))),
    curvature_derivative_term_H_linf=float(np.max(abs(curvature_cut))),connection_derivative_term_H_linf=float(np.max(abs(connection_cut))),bins=[])
for lo,hi in ((0,.015),(.015,.025),(.025,.035),(.035,.04),(.04,.05),(.05,.065)):
    mask=(rho>=lo-1e-14)&(rho<hi-1e-14)
    if np.any(mask):source['bins'].append(dict(bounds=[lo,hi],n=int(mask.sum()),
        actual_H_linf=float(np.max(abs(physical_H[mask]))),
        curvature_derivative_term_linf=float(np.max(abs(curvature_cut[mask]))),
        connection_derivative_term_linf=float(np.max(abs(connection_cut[mask])))))
report['free_scalar_geometry_source']=source
report['interpretation']='Global-log/core representation removed the dominant low-m momentum defect. Remaining near-hole M is predominantly unresolved m5/m6 on measured rings; outer companion-region M has lower-m meridional contributions. H is low-m and concentrated at/near the compact companion transition and its endpoint. This supports a bounded chosen-family test, not a claim that changing physical attenuation has already improved accuracy or that either state is converged.'
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(out/'free-source-scan.npz',points=points,rho=rho,H=physical_H,curvature_derivative_term=curvature_cut,connection_derivative_term=connection_cut)
print(json.dumps(dict(runs=[{k:r[k] for k in ('name','fixed_H_linf','fixed_Mnorm_linf','dense_H_linf','dense_Mnorm_linf')} for r in report['runs']],source=source),indent=2))
