"""Low-m puncture cusp: independent exact Cartesian jets and radial midpoints.

f=(x-b)*y/r_plus, W=(f,0,0). The old q*P coefficient has a directional
puncture corner; the constrained q*P/D numerator is analytic in t,eta.
This is interpolation/operator diagnosis only, without a solve.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_prolate import ProlatePunctureGrid,_interpolation


def exact(x,b):
    delta=x-np.array([b,0.,0.]);r=np.linalg.norm(delta,axis=-1);n=delta/r[:,None]
    u=delta[:,0]*delta[:,1];du=np.column_stack((delta[:,1],delta[:,0],np.zeros(len(x))))
    ddu=np.zeros((len(x),3,3));ddu[:,0,1]=ddu[:,1,0]=1
    ir=1/r;dir=-n/r[:,None]**2;ddir=(3*n[:,:,None]*n[:,None,:]-np.eye(3))/r[:,None,None]**3
    v=u*ir;d=du*ir[:,None]+u[:,None]*dir
    h=ddu*ir[:,None,None]+u[:,None,None]*ddir+du[:,:,None]*dir[:,None,:]+dir[:,:,None]*du[:,None,:]
    force=h[:,0,:]/3;force[:,0]+=np.trace(h,axis1=-2,axis2=-1)
    return v,d,h,force


def sample_sets(g):
    points=[];regions=[]
    theta=np.r_[0.,np.geomspace(1e-6,.08,24)]
    for r in (.3767,.423,.43,.49):
        for phi in (0.,.7):
            for sign in (-1,1):
                p=np.column_stack((sign*r*np.cos(theta),r*np.sin(theta)*np.cos(phi),r*np.sin(theta)*np.sin(phi)))
                points.extend(p);regions.extend(['fixed-r-layer']*len(p))
    s0=g.radial_coordinate;s1=(s0[1:]+s0[:-1])/2
    e0=g.polar_coordinate[-4:];e1=(e0[:-1]+e0[1:])/2
    for s,label_s in ((s0,'row'),(s1,'midpoint')):
        t=g._radial_map(s)[0];axis_r=g.b*(1+t)/(1-t);t=t[(axis_r>.3)&(axis_r<.49)]
        for e,label_e in ((e0,'row'),(e1,'midpoint'),(np.array([1.]),'axis')):
            eta=g._polar_map(e)[0]
            tt,ee,pp=np.meshgrid(t,eta,np.array([0.,.7]),indexing='ij')
            p=g._forward(tt,ee,pp).reshape(-1,3)
            points.extend(p);regions.extend([f'radial-{label_s}/polar-{label_e}']*len(p))
    dirs=np.array([[1,2,3],[-2,3,1],[3,-1,2]],float);dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    for radius in (1e-2,1e-3,1e-4):
        p=np.array([g.b,0,0])+radius*dirs
        points.extend(p);regions.extend([f'focus-{radius:g}']*len(p))
    return np.array(points),np.array(regions)


def run():
    output=Path(__file__).resolve().parent/'cusp01';output.mkdir(exist_ok=False)
    results=[];arrays={}
    for nt,ne in ((40,52),(40,72),(56,72)):
        for low in (False,True):
            g=ProlatePunctureGrid(.20233727083953934,.5,nt,ne,2,azimuth_points=9,
                radial_stretch=.2,polar_stretch=2.,focus_order=1,constrained_low_modes=low)
            t,e=np.meshgrid(g.t,g.eta,indexing='ij');xi=(1+t)/(1-t)
            if low:P=np.sqrt(2)*g.b*(xi*e-1)*(xi+e)/(1-t)
            else:P=np.sqrt(2)*g.b*(xi*e-1)/((1-t)*(xi-e))
            coeff=np.zeros(g.coefficient_shape);idx=g.modes.index(1);coeff[:,:,idx]=P
            raw_tau=max(abs(g.focus_constraint_values(coeff,scaled=False)),default=0.)
            if low:
                # Exact two-focus numerator constraints, independently enforced
                # with the minimal polynomial lift, not by rounding a defect.
                st=_interpolation(g.radial_coordinate,g.tw,[0.])[0]
                ze=_interpolation(g.polar_coordinate,g.ew,[-1.,1.])
                endpoints=np.einsum('i,qj,ij->q',st,ze,P)
                s,z=np.meshgrid(g.radial_coordinate,g.polar_coordinate,indexing='ij')
                P=P-(1-s)*((1-z)*endpoints[0]+(1+z)*endpoints[1])/2
                coeff[:,:,idx]=P
            lifted_tau=max(abs(g.focus_constraint_values(coeff,scaled=False)),default=0.)
            points,regions=sample_sets(g);v,d,h,force=exact(points,g.b)
            sampled=g.sample(coeff,points);hh=sampled['hessian']
            numeric_force=hh[:,0,:]/3;numeric_force[:,0]+=np.trace(hh,axis1=-2,axis2=-1)
            errors=dict(value=abs(sampled['values']-v),gradient=np.max(abs(sampled['gradient']-d),axis=-1),
                hessian=np.max(abs(hh-h),axis=(-2,-1)),divL=np.max(abs(numeric_force-force),axis=-1))
            row=dict(radial_points=nt,polar_points=ne,constrained_low_modes=low,
                raw_focus_value_tau=float(raw_tau),lifted_focus_value_tau=float(lifted_tau),regions={})
            for region in dict.fromkeys(regions):
                mask=regions==region;row['regions'][region]={k:float(np.max(a[mask])) for k,a in errors.items()}
            key=f'n{nt}-p{ne}-low{int(low)}';arrays[key+'_points']=points;arrays[key+'_regions']=regions
            arrays[key+'_exact_divL']=force;arrays[key+'_sampled_divL']=numeric_force
            results.append(row);print(json.dumps(row),flush=True)
    report=dict(status='manufactured-corner-and-axis-diagnosis-not-solved-binary-acceptance',
        field='f=(x-b)y/r_plus; W=(f,0,0)',rows=results,
        qualification='New numerator sampled from exact analytic formula and its two m1 focus constraints enforced with an independent low-degree lift. Exact Cartesian product/quotient derivatives supply forcing. Native radial rows, radial midpoints, polar midpoints, exact ordinary axis, shrinking angular layer and puncture neighborhoods are separate. No gauge, layer, or free-data change; no elliptic solve.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),ROOT/'python/hyperboloidal_prolate.py']})
    np.savez_compressed(output/'profiles.npz',**arrays)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run()
