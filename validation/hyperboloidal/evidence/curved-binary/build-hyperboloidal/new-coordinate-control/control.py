"""Independent manufactured low-m rational control; no elliptic solve.

Uses the frozen grid's legacy/default basis only. The new factors, quotient
jets and focus constraints are assembled here independently of the optional
production constrained_low_modes implementation.
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
from scipy.fft import dct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'python'))
spec=importlib.util.spec_from_file_location('frozen_prolate_control',HERE/'frozen_prolate.py')
gmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(gmod)
spec=importlib.util.spec_from_file_location('local_jet_control',ROOT/'validation/hyperboloidal/audit_puncture_completion.py')
jmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(jmod)


def exact(points,case,b):
    count=len(points); v=np.zeros((count,3));g=np.zeros((count,3,3));h=np.zeros((count,3,3,3))
    if case=='smooth':
        v[:]=[1.,-.2,.4];v+=points
        g[:]=np.eye(3)
        for i,j,k in ((0,1,2),(1,0,2),(2,0,1)):
            v[:,i]+=.3*points[:,j]*points[:,k]
            g[:,i,j]+=.3*points[:,k];g[:,i,k]+=.3*points[:,j]
            h[:,i,j,k]=h[:,i,k,j]=.3
    else:
        v[:]=[.7,-.4,.3]
        for side in (-1,1):
            x=points-np.array([side*b,0,0]);r=np.linalg.norm(x,axis=-1)
            c=np.array([.2,1.,.3])*side
            if case=='rhoY2': f,fp,fpp=r,np.ones(count),np.zeros(count)
            else: f,fp,fpp=r*np.log(r/.005),np.log(r/.005)+1,1/r
            jets=jmod.radial_vector_jets(x,c,f,fp,fpp)
            v+=jets[0];g+=jets[1];h+=jets[2]
    return dict(values=v,gradient=g,hessian=h)


def constraints(grid,order):
    n,m=grid.coefficient_shape[:2]
    I0=gmod._interpolation(grid.radial_coordinate,grid.tw,[0.])[0]
    Is=np.einsum('i,ij->j',I0,grid.Ds)
    rows=[]
    Ds=4*grid._radial_map(np.array([0.]))[1][0]
    for end in (-1.,1.):
        Iz=gmod._interpolation(grid.polar_coordinate,grid.ew,[end])[0]
        dz=np.einsum('i,ij->j',Iz,grid.Dz)
        rows.append(np.outer(I0,Iz).ravel())
        if order==0:
            Dz=-2*end*grid._polar_map(np.array([end]))[1][0]
            rows.append((Dz*np.outer(Is,Iz)-Ds*np.outer(I0,dz)).ravel())
    s,z=np.meshgrid(grid.radial_coordinate,grid.polar_coordinate,indexing='ij')
    lifts=[]
    for end in (-1.,1.):
        L=(1+end*z)/2
        lifts.append(((1-s)*L).ravel())
        if order==0:lifts.append((s*(1-s)*L).ravel())
    return np.array(rows),np.array(lifts).T


def rational_coefficients(grid,old):
    new=old.copy()
    xi=(1+grid.t)/(1-grid.t)
    D=xi[:,None]**2-grid.eta[None,:]**2
    defects=[]
    for mode in (0,1,-1):
        j=grid.modes.index(mode)
        numerator=(old[:,:,j]*D[:,:,None]).reshape(-1,3)
        C,L=constraints(grid,abs(mode))
        before=np.einsum('ij,jk->ik',C,numerator)
        amplitudes=np.linalg.solve(np.einsum('ij,jk->ik',C,L),before)
        correction=np.einsum('ij,jk->ik',L,amplitudes)
        numerator-=correction
        after=np.einsum('ij,jk->ik',C,numerator)
        new[:,:,j]=numerator.reshape(old.shape[:2]+(3,))
        defects.append(dict(mode=mode,before=before.tolist(),after=after.tolist(),
                            nodal_lift_max=float(np.max(abs(correction)))))
    return new,defects


def rational_sample(grid,c,points):
    # Sample one legacy Fourier mode at a time, then apply the new quotient
    # exactly. This never calls the production new-basis path or tau routine.
    D,dD,ddD=grid._focus_product_jets(points)
    ig=-dD/D[:,None]**2
    ih=2*dD[:,:,None]*dD[:,None,:]/D[:,None,None]**3-ddD/D[:,None,None]**2
    out=dict(values=np.zeros((len(points),3)),gradient=np.zeros((len(points),3,3)),hessian=np.zeros((len(points),3,3,3)))
    for j,mode in enumerate(grid.modes):
        isolated=np.zeros_like(c);isolated[:,:,j]=c[:,:,j]
        q=grid.sample(isolated,points)
        v,g,h=q['values'],q['gradient'],q['hessian']
        if abs(mode)<=1:
            out['values']+=v/D[:,None]
            out['gradient']+=g/D[:,None,None]+v[:,:,None]*ig[:,None,:]
            out['hessian']+=h/D[:,None,None,None]+v[:,:,None,None]*ih[:,None,:,:]
            out['hessian']+=g[:,:,:,None]*ig[:,None,None,:]+ig[:,None,:,None]*g[:,:,None,:]
        else:
            for key in out:out[key]+=q[key]
    return out


def metrics(observed,expected,rho,mask):
    result={}
    for key in observed:
        error=observed[key][mask]-expected[key][mask]
        result[key+'_linf']=float(np.max(abs(error)))
    H=observed['hessian']-expected['hessian']
    momentum=np.trace(H,axis1=-2,axis2=-1)+np.einsum('njij->ni',H)/3
    result['rho_hessian_linf']=float(np.max(abs(H[mask])*rho[mask,None,None,None]))
    result['rho_flat_vector_operator_linf']=float(np.max(abs(momentum[mask])*rho[mask,None]))
    return result


def tail(c):
    v=dct(dct(c,type=2,axis=0),type=2,axis=1)/(c.shape[0]*c.shape[1])
    v[0]*=.5;v[:,0]*=.5
    norm=np.sqrt(np.sum(v*v))
    return dict(radial_last4_relative=float(np.linalg.norm(v[-4:])/norm),
                polar_last4_relative=float(np.linalg.norm(v[:,-4:])/norm))


def main():
    b=.2023372708395
    rng=np.random.default_rng(72418)
    n=rng.normal(size=(12,3));n/=np.linalg.norm(n,axis=-1)[:,None]
    points=[];regions=[]
    for side in (-1,1):
        for rho in (1e-5,1e-4,1e-3,.005,.0083,.012,.04):
            points.extend(side*np.array([b,0,0])+rho*n)
            regions.extend(['near-horizon' if rho==.0083 else 'focus']*len(n))
    for x in (-.45,-.3,-.1,0,.1,.3,.45):
        for offset in (0.,1e-6,1e-5):
            points.append([x,offset,.7*offset]);regions.append('axis')
    for _ in range(100):
        x=rng.uniform(-.4,.4,size=3)
        if np.linalg.norm(x)<.45:points.append(x);regions.append('bulk')
    points=np.array(points);regions=np.array(regions)
    rho=np.minimum(np.linalg.norm(points-[b,0,0],axis=-1),np.linalg.norm(points+[b,0,0],axis=-1))
    reports=[];arrays=dict(points=points,rho=rho,regions=regions)
    for N,M in ((20,28),(32,44),(40,52)):
        grid=gmod.ProlatePunctureGrid(b,radial_points=N,polar_points=M,mmax=2,azimuth_points=9,
            radial_stretch=.2,polar_stretch=2.,focus_order=1,constrained_low_modes=False)
        for case in ('smooth','rhoY2','rhoLogY2'):
            target=exact(grid.xyz,case,b)
            old=grid.fit_values(target['values'])
            new,defects=rational_coefficients(grid,old)
            expected=exact(points,case,b)
            before=grid.sample(old,points);after=rational_sample(grid,new,points)
            report=dict(N=N,M=M,case=case,constraints=defects,old_tail=tail(old),new_numerator_tail=tail(new),regions={})
            for region in ('focus','near-horizon','axis','bulk'):
                mask=regions==region
                report['regions'][region]=dict(old=metrics(before,expected,rho,mask),new=metrics(after,expected,rho,mask))
            reports.append(report)
            for method,value in (('old',before),('new',after),('exact',expected)):
                for key,array in value.items():arrays[f'N{N}_{case}_{method}_{key}']=array
    result=dict(status='manufactured representation control only; no elliptic solve',
        interpretation='old and new share frozen legacy interpolation; quotient factors and focus constraint lifts are independently assembled',
        points=len(points),reports=reports,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),HERE/'frozen_prolate.py',ROOT/'validation/hyperboloidal/audit_puncture_completion.py')})
    (HERE/'report-with-horizon.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(HERE/'profiles-with-horizon.npz',**arrays)
    for report in reports:
        focus=report['regions']['focus'];axis=report['regions']['axis']
        print(report['N'],report['case'],'focus rhoL',focus['old']['rho_flat_vector_operator_linf'],focus['new']['rho_flat_vector_operator_linf'],
            'axis Hess',axis['old']['hessian_linf'],axis['new']['hessian_linf'],
            'rho.0083 L',report['regions']['near-horizon']['old']['rho_flat_vector_operator_linf'],report['regions']['near-horizon']['new']['rho_flat_vector_operator_linf'])


if __name__=='__main__':main()
