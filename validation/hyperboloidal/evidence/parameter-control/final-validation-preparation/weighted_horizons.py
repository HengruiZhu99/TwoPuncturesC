"""Independent weighted SciPy-harmonic checks of fixed native FastFlow surfaces.

No new finder iteration or geometry modification. Native harmonics are not used.
All input geometry modules and the native seed library are the saved snapshot.
"""
import sys, json, hashlib, time, argparse
from pathlib import Path
import numpy as np
from scipy.special import sph_harm
from numpy.polynomial.legendre import leggauss

root=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',type=Path,action='append',required=True,
                    help='Saved horizon directory with context.json and per-hole trial/result files')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--orders',type=int,nargs='+',default=[48,64])
parser.add_argument('--holes',type=int,nargs='+',default=[0,1])
args=parser.parse_args()
if min(args.orders)<2:parser.error('angular orders must be at least two')
out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
run0=args.run[0].resolve()
ctx=json.loads((run0/'context.json').read_text())
sys.path.insert(0,ctx['source_snapshot'])
import hyperboloidal_hispid as hispid
native=Path(ctx['native_seed_library'])
metadata=json.loads((Path(ctx['source_snapshot']).parent/'report.json').read_text())
hispid.build_bridge=lambda **kw:(native,metadata['bridge_source_sha256'])
from hyperboloidal_binary_sampler import BinaryCTTSampler

digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sampler=BinaryCTTSampler.from_archive(ctx['solution'])
started=time.monotonic()

def angular_jets(data,th,ph):
    """Weighted sums using SciPy's stable complex associated-Legendre function."""
    lmax=len(data['a0'])-1
    result=[np.zeros_like(th) for _ in range(6)]
    cot=1/np.tan(th);sin2=np.sin(th)**2
    for ell in range(lmax+1):
      for m in range(ell+1):
        ac=data['a0'][ell] if m==0 else data['ac'][ell*(lmax+1)+m]
        ass=0. if m==0 else data['as'][ell*(lmax+1)+m]
        z=sph_harm(m,ell,ph,th)
        dz=m*cot*z
        if m<ell:
            dz+=np.sqrt((ell-m)*(ell+m+1))*np.exp(-1j*ph)*sph_harm(m+1,ell,ph,th)
        ddz=(-ell*(ell+1)+m*m/sin2)*z-cot*dz
        scale=1. if m==0 else np.sqrt(2.)
        result[0]+=scale*(ac*z.real+ass*z.imag)
        result[1]+=scale*(ac*dz.real+ass*dz.imag)
        result[2]+=scale*m*(-ac*z.imag+ass*z.real)
        result[3]+=scale*(ac*ddz.real+ass*ddz.imag)
        result[4]+=scale*m*(-ac*dz.imag+ass*dz.real)
        result[5]+=-m*m*scale*(ac*z.real+ass*z.imag)
    return result

def evaluate(data,center,ntheta=None):
    if ntheta is None:
        th,ph,qw=(np.array(data[k]) for k in ('theta','phi','weights'))
    else:
        mu,muw=leggauss(ntheta);ph1=np.arange(2*ntheta)*np.pi/ntheta
        th,ph=np.meshgrid(np.arccos(mu),ph1,indexing='ij')
        th,ph=th.ravel(),ph.ravel()
        qw=np.repeat(muw,2*ntheta)*np.pi/ntheta
    r,rt,rp,rtt,rtp,rpp=angular_jets(data,th,ph)
    n=np.array([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]).T
    et=np.array([np.cos(th)*np.cos(ph),np.cos(th)*np.sin(ph),-np.sin(th)]).T
    ep=np.array([-np.sin(ph),np.cos(ph),np.zeros_like(ph)]).T
    outer=lambda a,b:a[:,:,None]*b[:,None,:]
    gS=rt[:,None]*et+(rp/np.sin(th))[:,None]*ep
    hS=rtt[:,None,None]*outer(et,et)+(rt/np.tan(th)+rpp/np.sin(th)**2)[:,None,None]*outer(ep,ep)
    hS+=(rtp/np.sin(th)-rp*np.cos(th)/np.sin(th)**2)[:,None,None]*(outer(et,ep)+outer(ep,et))
    gradF=n-gS/r[:,None]
    hessF=(np.eye(3)-outer(n,n))/r[:,None,None]-(hS-outer(n,gS)-outer(gS,n))/r[:,None,None]**2
    delta=r[:,None]*n;x=center+delta
    geom=sampler.physical(x)
    gamma,K,dg=geom['gamma'],geom['K_cov'],geom['dgamma']
    inv=np.linalg.inv(gamma)
    up=np.einsum('nij,nj->ni',inv,gradF)
    norm=np.sqrt(np.einsum('ni,ni->n',up,gradF))
    normal=up/norm[:,None]
    Gamma=np.zeros((len(x),3,3,3))
    for i in range(3):
      for j in range(3):
       for k in range(3):
        for a in range(3):
            Gamma[:,i,j,k]+=.5*inv[:,i,a]*(dg[:,a,k,j]+dg[:,a,j,k]-dg[:,j,k,a])
    cov=hessF-np.einsum('nkij,nk->nij',Gamma,gradF)
    H=(np.einsum('nij,nij->n',inv,cov)/norm
       -np.einsum('ni,nj,nij->n',up,up,cov)/norm**3
       +np.einsum('ni,nj,nij->n',normal,normal,K)-np.einsum('nij,nij->n',inv,K))
    xt=rt[:,None]*n+r[:,None]*et
    xp=rp[:,None]*n+(r*np.sin(th))[:,None]*ep
    gt=np.einsum('ni,nij,nj->n',xt,gamma,xt)
    gp=np.einsum('ni,nij,nj->n',xp,gamma,xp)
    gtp=np.einsum('ni,nij,nj->n',xt,gamma,xp)
    da=qw*np.sqrt(gt*gp-gtp**2)/np.sin(th)
    area=np.sum(da)
    Knormal=np.einsum('nij,nj->ni',K,normal)
    spin=np.sum(da[:,None]*np.cross(delta,Knormal),axis=0)/(8*np.pi)
    Knn=np.einsum('ni,ni->n',normal,Knormal)
    projected_spin=spin-np.sum((da*Knn)[:,None]*np.cross(delta,gradF/norm[:,None]),axis=0)/(8*np.pi)
    mass=np.sqrt(area/(16*np.pi)+4*np.pi*np.dot(spin,spin)/area)
    report=dict(ntheta=len(np.unique(th)),nphi=len(np.unique(ph)),samples=len(th),
        expansion_rms=float(np.sqrt(np.sum(da*H*H)/area)),expansion_linf=float(np.max(abs(H))),
        area=float(area),spin=spin.tolist(),mass=float(mass),chi=(spin/mass**2).tolist(),
        tangent_projected_coordinate_spin=projected_spin.tolist(),
        tangent_projection_spin_change=(projected_spin-spin).tolist(),
        minimum_radius=float(np.min(r)),maximum_radius=float(np.max(r)))
    arrays=dict(points=x,H=H,weights=da,radius=r)
    if ntheta is None:
        nativeH=np.array(data['flow_source'])/norm
        report['native_independent_expansion_difference_linf']=float(np.max(abs(H-nativeH)))
        report['native_reported_expansion_rms']=data['expansion_rms']
        report['native_area_relative_difference']=float((area-data['area'])/data['area'])
        report['native_spin_difference']=(spin-np.array(data['spin'])).tolist()
        arrays['native_H']=nativeH
    return report,arrays

thresholds=dict(expansion_rms=1e-8,area_relative_change=1e-9,
                dimensionless_spin_vector_change=1e-8,
                native_independent_expansion_difference_linf=1e-10)
report=dict(status='running',qualified=False,thresholds=thresholds,archive=ctx['solution'],
    archive_sha256=digest(ctx['solution']),source_snapshot=ctx['source_snapshot'],
    native_seed_library_sha256=digest(native),observer_sha256=digest(__file__),
    method='SciPy complex harmonics with analytic ladder/PDE derivatives; Cartesian level-set expansion; full physical induced area and coordinate-rotation spin.',
    limitations='Fixed represented geometry and surfaces; not continuum elliptic error bounds, AKV spin, or independent finder iteration.',surfaces=[])

def save():
    report['elapsed_seconds']=time.monotonic()-started
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

cases=[]
for folder in args.run:
    folder=folder.resolve()
    other_context=json.loads((folder/'context.json').read_text())
    if digest(other_context['solution'])!=report['archive_sha256']:
        raise ValueError('all runs must refer to the same physical archive')
    for hole in args.holes:
        cases.append((folder,hole))
for run,hole in cases:
    path=run/f'hole-{hole}.last_trial.json'
    data=json.loads(path.read_text())
    native_ntheta=len(np.unique(data['theta']))
    orders=(None,)+tuple(n for n in args.orders if n!=native_ntheta)
    native_result=json.loads((run/f'hole-{hole}.result.json').read_text())
    surface=dict(run=str(run),hole=hole,lmax=len(data['a0'])-1,
        trial_sha256=digest(path),result_sha256=digest(run/f'hole-{hole}.result.json'),
        qualified=False,quadratures=[])
    report['surfaces'].append(surface)
    for order in orders:
        metrics,arrays=evaluate(data,np.array(native_result['center']),order)
        surface['quadratures'].append(metrics)
        tag=f'l{surface["lmax"]}-hole{hole}-n{metrics["ntheta"]}'
        np.savez_compressed(out/(tag+'.npz'),**arrays)
        print(json.dumps(dict(tag=tag,**metrics)),flush=True)
        save()
    reference=surface['quadratures'][0]
    for q in surface['quadratures']:
        q['area_relative_change_from_native_grid']=float((q['area']-reference['area'])/reference['area'])
        q['mass_change_from_native_grid']=q['mass']-reference['mass']
        q['spin_change_from_native_grid']=(np.array(q['spin'])-reference['spin']).tolist()
        q['chi_change_from_native_grid']=(np.array(q['chi'])-reference['chi']).tolist()
    surface['qualified']=bool(all(q['expansion_rms']<thresholds['expansion_rms']
        and abs(q['area_relative_change_from_native_grid'])<thresholds['area_relative_change']
        and max(abs(np.array(q['chi_change_from_native_grid'])))<thresholds['dimensionless_spin_vector_change']
        for q in surface['quadratures']) and reference['native_independent_expansion_difference_linf']<1e-10)
    save()
report['geometry_modules']={name:dict(path=module.__file__,sha256=digest(module.__file__))
    for name,module in sys.modules.items() if name.startswith('hyperboloidal_') and getattr(module,'__file__',None)}
report['qualified']=all(s['qualified'] for s in report['surfaces'])
report['status']='complete';save()
print(json.dumps(dict(qualified=report['qualified'],elapsed_seconds=report['elapsed_seconds'])),flush=True)
