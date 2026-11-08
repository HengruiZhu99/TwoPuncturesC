"""Scratch native free-data control; no main edits and no elliptic solve.

The two-center rational companion filter CHANGES physical free data.
It is not a scalar/vector split equivalence or a vacuum binary solution.
"""
from pathlib import Path
import hashlib,importlib.util,json,shutil,sys,time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'python'))
spec=importlib.util.spec_from_file_location('frozen_companion_provider',HERE/'frozen_hispid.py')
frozen=importlib.util.module_from_spec(spec);sys.modules[spec.name]=frozen;spec.loader.exec_module(frozen)
HiSpIDHyperboloidalFreeData,build_bridge=frozen.HiSpIDHyperboloidalFreeData,frozen.build_bridge
from hyperboloidal_curved_verify import metric_geometry_from_jets,longitudinal_from_jets


def native_copy():
    names=['src/hyperboloidal_hispid_bridge.cpp','src/HiSpID_geometry_kernels.hpp',
        'src/HiSpID_geometry_types.hpp','src/HiSpID_jets.hpp','src/HiSpID_trumpet.hpp',
        'include/HiSpID.h','include/PunctureKrylov.h','include/PunctureExecution.h']
    native=HERE/'native'
    hashes={}
    for name in names:
        baseline=HERE/'compact-native'/name;baseline.parent.mkdir(parents=True,exist_ok=True)
        if not baseline.exists():shutil.copy2(ROOT/name,baseline)
        source=baseline;target=native/name;target.parent.mkdir(parents=True,exist_ok=True)
        hashes[name]=hashlib.sha256(source.read_bytes()).hexdigest()
        if not target.exists():shutil.copy2(source,target)
    path=native/'src/hyperboloidal_hispid_bridge.cpp'
    text=path.read_text()
    old='''        double center[3];for(int j=0;j<3;++j)center[j]=k*holes[b].center[j];
        f=f*hispid::inner(radius(x,center),inner_lo,inner_hi);'''
    new='''        // SCRATCH CONTROL ONLY: normalized two-center quartic filter.
        Jet own2,other2; double separation2=0;
        for(int j=0;j<3;++j){
          Jet da=x[j]-Jet(k*holes[a].center[j]);
          Jet db=x[j]-Jet(k*holes[b].center[j]);
          own2=own2+da*da;other2=other2+db*db;
          double sep=k*(holes[a].center[j]-holes[b].center[j]);separation2+=sep*sep;
        }
        const double L=.5*(inner_lo+inner_hi);
        const double ratio4=L*L*L*L/(separation2*separation2);
        Jet own4=own2*own2,other4=other2*other2;
        f=f*other4/(other4+Jet(ratio4)*own4);'''
    if old in text:path.write_text(text.replace(old,new))
    elif new not in text:raise RuntimeError('scratch bridge does not match the declared patch')
    library,modified=build_bridge(root=native,build_dir=HERE/'library')
    compact_library,_=build_bridge(root=HERE/'compact-native',build_dir=HERE/'compact-library')
    return library,compact_library,hashes,modified


def filters(points,centers,L):
    dist=np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=-1)
    d=np.linalg.norm(centers[0]-centers[1])
    raw=dist**4
    return np.stack([raw[:,1]/(raw[:,1]+(L/d)**4*raw[:,0]),
                     raw[:,0]/(raw[:,0]+(L/d)**4*raw[:,1])],axis=1)


def reconstructed_M(provider,points,free,L):
    centers=np.array([p['center']for p in provider.punctures])
    f=filters(points,centers,L);F=free['outer_weight'];h=free['h']
    raw=np.zeros((len(points),3,3));BY=np.zeros_like(raw)
    for index,p in enumerate(provider.punctures):
        seed=provider.isolated(points,index)
        raw+=(F*f[:,index])[:,None,None]*seed['M_cov']
        x=points-p['center'];r=np.linalg.norm(x,axis=-1);n=x/r[:,None];P=p['orbital_momentum_compact'];pn=np.einsum('ni,i->n',n,P)
        B=P[None,:,None]*n[:,None,:]+n[:,:,None]*P[None,None,:]-(np.eye(3)-n[:,:,None]*n[:,None,:])*pn[:,None,None]
        BY+=(1.5*F*f[:,index]/r**2)[:,None,None]*B
    raw+=np.einsum('nia,njb,nab->nij',h,h,BY)
    return raw-h*np.einsum('nij,nij->n',free['hinv'],raw)[:,None,None]/3


def fd_observer(provider,points,step):
    offsets=[np.zeros(3)];axes={};planes={}
    nodes=(-2,-1,1,2)
    for axis in range(3):
        axes[axis]=[]
        for q in nodes:axes[axis].append(len(offsets));offsets.append(q*np.eye(3)[axis])
    for a in range(3):
        for b in range(a+1,3):
            indices=[]
            for j in nodes:
                row=[]
                for k in nodes:row.append(len(offsets));offsets.append(j*np.eye(3)[a]+k*np.eye(3)[b])
                indices.append(row)
            planes[a,b]=indices
    x=points[:,None,:]+step[:,None,None]*np.array(offsets)[None,:,:]
    native=provider._native(x.reshape(-1,3),provider.holes,False)
    h=native['h'].reshape(len(points),len(offsets),3,3)
    M=native['M_up'].reshape(len(points),len(offsets),3,3)
    native_dh=native['dh'].reshape(len(points),len(offsets),3,3,3)
    g=h[:,0];first=np.array([1/12,-2/3,2/3,-1/12]);second=np.array([-1,16,16,-1])/12
    dh=np.empty((len(points),3,3,3));ddh=np.empty((len(points),3,3,3,3));dM=np.empty_like(dh)
    ddh_from_dh=np.empty_like(ddh)
    for a,index in axes.items():
        dh[...,a]=np.einsum('j,njab->nab',first,h[:,index]-g[:,None])/step[:,None,None]
        dM[...,a]=np.einsum('j,njab->nab',first,M[:,index]-M[:,0,None])/step[:,None,None]
        ddh_from_dh[...,a]=np.einsum('j,njabk->nabk',first,native_dh[:,index]-native_dh[:,0,None])/step[:,None,None,None]
        ddh[...,a,a]=np.einsum('j,njab->nab',second,h[:,index]-g[:,None])/step[:,None,None]**2
    for (a,b),index in planes.items():
        centered=h[:,np.array(index)]-h[:,axes[a]][:,:,None]-h[:,axes[b]][:,None,:]+g[:,None,None]
        ddh[...,a,b]=ddh[...,b,a]=np.einsum('j,k,njkab->nab',first,first,centered)/step[:,None,None]**2
    geo=metric_geometry_from_jets(g,dh,ddh)
    G=geo['Gamma']
    div=np.einsum('nijj->ni',dM)+np.einsum('nijk,nkj->ni',G,M[:,0])+np.einsum('njjk,nik->ni',G,M[:,0])
    return dict(dh=dh,ddh=ddh,ddh_from_dh=ddh_from_dh,dM_up=dM,divM=div,R=geo['R'])


def coupled_sources(provider,x):
    f=provider.sample(x)
    L=longitudinal_from_jets(f['h'],f['dh'],f['ddh'],f['W0'],f['dW0'],f['ddW0'])
    A=f['M_up']+L['L_up'];Ac=np.einsum('nia,njb,nab->nij',f['h'],f['h'],A)
    lap=np.einsum('nij,nij->n',f['hinv'],f['ddpsi_seed']-np.einsum('nkij,nk->nij',f['Gamma'],f['dpsi_seed']))
    H=lap-f['R']*f['psi_seed']/8+np.einsum('nij,nij->n',A,Ac)/(8*f['psi_seed']**7)
    return f,H,f['divM']+L['div_L']


def main():
    started=time.monotonic();library,compact_library,before,modified=native_copy()
    compact=HiSpIDHyperboloidalFreeData(scalar_seed='sum',background_vector='core-zero',
        scalar_outer_window=(.6,.6402906611935943),log_profile='global',library=compact_library)
    rational=HiSpIDHyperboloidalFreeData(reference=compact.reference,library=library,scalar_seed='sum',
        background_vector='core-zero',scalar_outer_window=compact.scalar_outer_window,log_profile='global')
    L=.0275;centers=np.array([p['center']for p in compact.punctures])
    directions=np.array([[.3,.4,.5],[-.6,.2,.4],[.1,-.9,.2]]);directions/=np.linalg.norm(directions,axis=1)[:,None]
    points=np.concatenate([p['center']+r*directions for p in compact.punctures for r in (.005,.015,.0275,.04,.08)]
        +[np.array([[0.,.1,.03],[.51,.02,.01],[.59,.01,.02],[.6,0,0],[.8,0,0],[0,0,1.]])])
    f=rational.sample(points);old=compact.sample(points)
    model=reconstructed_M(rational,points,f,L)
    trace=np.einsum('nij,nij->n',f['hinv'],f['M_cov'])
    radius=np.min(np.linalg.norm(points[:,None,:]-centers[None,:,:],axis=-1),axis=1)
    steps=np.minimum(.001,.02*radius)
    checks=[];profiles=dict(points=points)
    for fraction in (1.,.5,.25,.125):
        seen=fd_observer(rational,points,steps*fraction);entry=dict(step_fraction=fraction)
        for key in ('dh','ddh','ddh_from_dh','dM_up','divM','R'):
            target=f['ddh' if key=='ddh_from_dh' else key]
            delta=seen[key]-target
            entry[key+'_linf']=float(np.max(abs(delta)))
            entry[key+'_normalized_linf']=float(np.max(abs(delta)/(1+abs(target))))
            profiles[f'fd_{fraction}_{key}']=seen[key]
        checks.append(entry)
    asymptotic=[]
    for r in (.004,.002,.001,.0005,.00025,.000125,.0000625):
        x=centers[0]+r*directions
        fc,Hc,Mc=coupled_sources(compact,x);fr,Hr,Mr=coupled_sources(rational,x)
        hdiff=np.max(abs(fr['h']-fc['h']));dhdiff=np.max(abs(fr['dh']-fc['dh']));ddhdiff=np.max(abs(fr['ddh']-fc['ddh']))
        weights=filters(x,centers,L)
        d=np.linalg.norm(centers[0]-centers[1]);own4=np.linalg.norm(x-centers[0],axis=-1)**4;other4=np.linalg.norm(x-centers[1],axis=-1)**4
        deficit=(L/d)**4*own4/(other4+(L/d)**4*own4)
        asymptotic.append(dict(rho=r,retained_weight_deficit_over_rho4=float(np.max(deficit)/r**4),
            retained_weight_rounded_to_one=bool(np.all(weights[:,0]==1)),
            suppressed_weight_over_rho4=float(np.max(weights[:,1])/r**4),
            h_difference_over_rho4=float(hdiff/r**4),dh_difference_over_rho3=float(dhdiff/r**3),ddh_difference_over_rho2=float(ddhdiff/r**2),
            scalar_source_difference=float(np.max(abs(Hr-Hc))),scalar_source_difference_over_rho=float(np.max(abs(Hr-Hc))/r),
            momentum_source_difference=float(np.max(abs(Mr-Mc))),
            compact_rho2_momentum_source=float(r*r*np.max(abs(Mc))),rational_rho2_momentum_source=float(r*r*np.max(abs(Mr)))))
        for name,value in [('points',x),('compact_H',Hc),('rational_H',Hr),('compact_M',Mc),('rational_M',Mr)]:profiles[f'rho_{r}_{name}']=value
    report=dict(status='different constraint free-data construction; native/provider control only, no elliptic solve or vacuum qualification',
        filter='f_A=rho_B^4/(rho_B^4+(L/d)^4*rho_A^4)',L=L,centers=centers.tolist(),
        native_library=str(library),source_hashes_before=before,scratch_source_hashes=modified,
        source_hashes_after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()for name in before},
        minimum_metric_eigenvalue=float(np.min(np.linalg.eigvalsh(f['h']))),
        trace_normalized_linf=float(np.max(abs(trace)/(1+np.linalg.norm(f['M_cov'],axis=(1,2))))),
        independently_reconstructed_M_relative_linf=float(np.max(abs(model-f['M_cov'])/(1+abs(f['M_cov'])))),
        free_metric_difference_linf=float(np.max(abs(f['h']-old['h']))),
        unchanged_scalar_seed=bool(np.array_equal(f['psi_seed'],old['psi_seed'])),
        unchanged_W0=bool(np.array_equal(f['W0'],old['W0'])),
        flat_collar_exact=bool(np.array_equal(f['h'][-3:],np.broadcast_to(np.eye(3),(3,3,3)))and np.all(f['M_cov'][-3:]==0)),
        fd_checks=checks,puncture_asymptotic=asymptotic,seconds=time.monotonic()-started)
    (HERE/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(HERE/'profiles.npz',**profiles)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
