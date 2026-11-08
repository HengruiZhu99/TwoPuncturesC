"""Independent smooth low-m Cartesian-vector/axis consistency control.

No elliptic solve. Analytic Cartesian polynomials determine both forcing
and expected jets; coefficients are obtained from explicit modal formulas.
This distinguishes a smooth-field derivative/projection bug from the
unresolved puncture remainder of an actual binary state.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'python'))
from hyperboloidal_prolate import ProlatePunctureGrid


def analytic(points):
    x,y,z=points.T
    v=np.stack((np.ones_like(x),x,y,z,x*y,y*y-z*z,y*z,x*x+y*y+z*z),axis=-1)
    d=np.zeros((len(x),8,3));h=np.zeros((len(x),8,3,3))
    d[:,1:4]=np.eye(3)
    d[:,4,0],d[:,4,1]=y,x
    d[:,5,1],d[:,5,2]=2*y,-2*z
    d[:,6,1],d[:,6,2]=z,y
    d[:,7]=2*points
    h[:,4,0,1]=h[:,4,1,0]=1
    h[:,5,1,1],h[:,5,2,2]=2,-2
    h[:,6,1,2]=h[:,6,2,1]=1
    h[:,7]=2*np.eye(3)
    return v,d,h


def coefficients(g):
    t,e=np.meshgrid(g.t,g.eta,indexing='ij');xi=(1+t)/(1-t);b=g.b
    c=np.zeros(g.coefficient_shape+(8,));m={m:i for i,m in enumerate(g.modes)}
    c[:,:,m[0],0]=1;c[:,:,m[0],1]=b*xi*e
    c[:,:,m[1],2]=np.sqrt(2)*b/(1-t)
    c[:,:,m[-1],3]=np.sqrt(2)*b/(1-t)
    c[:,:,m[1],4]=np.sqrt(2)*b*b*xi*e/(1-t)
    c[:,:,m[2],5]=2*np.sqrt(2)*b*b/(1-t)**2
    c[:,:,m[-2],6]=np.sqrt(2)*b*b/(1-t)**2
    c[:,:,m[0],7]=b*b*(xi*xi+e*e-1)
    D=xi*xi-e*e
    c *= D[:,:,None,None]**np.array(g.focus_powers)[None,None,:,None]
    return c


def run():
    output=Path(__file__).resolve().parent/'control01';output.mkdir(exist_ok=False)
    theta=np.concatenate(([0.],np.geomspace(1e-6,.08,30)))
    positions=[];labels=[]
    for sign in (-1,1):
        for r in (.423,.43,.49):
            for angle in (0.,.37,1.1):
                positions.extend(np.stack((sign*r*np.cos(theta),r*np.sin(theta)*np.cos(angle),r*np.sin(theta)*np.sin(angle)),axis=-1))
                labels.extend([(sign,r,angle,t) for t in theta])
    positions.extend([[0,0,0],[.1,0,0],[-.1,0,0]]);labels.extend([(0,0,0,0)]*3)
    points=np.asarray(positions);labels=np.asarray(labels)
    # Four physical fields: scalar r^2 and three deliberately coupled
    # Cartesian-vector components with both real m1/m2 sectors.
    C=np.array([[0,0,1,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
                [0,2,0,-2],[0,3,0,0],[0,0,-.3,1],[1,0,1,0]],float)*100
    expected=analytic(points)
    exact=[np.einsum('na,ab->nb',expected[0],C),
           np.einsum('nai,ab->nbi',expected[1],C),np.einsum('naij,ab->nbij',expected[2],C)]
    exact_operator=np.trace(exact[2][:,1:],axis1=-2,axis2=-1)+np.einsum('njij->ni',exact[2][:,1:])/3
    rows=[];arrays=dict(points=points,labels=labels,exact_values=exact[0],exact_gradient=exact[1],exact_hessian=exact[2],exact_vector_operator=exact_operator)
    for nt,ne in ((40,52),(56,72)):
        for low_modes in (False,True):
            g=ProlatePunctureGrid(.20233727083953934,.5,nt,ne,2,azimuth_points=9,
                radial_stretch=.2,polar_stretch=2.,focus_order=1,constrained_low_modes=low_modes)
            c=np.einsum('ijma,ab->ijmb',coefficients(g),C)
            jets=g.sample(c,points)
            h=jets['hessian'][:,1:]
            actual_operator=np.trace(h,axis1=-2,axis2=-1)+np.einsum('njij->ni',h)/3
            row=dict(radial_points=nt,polar_points=ne,constrained_low_modes=low_modes,
                values_linf=float(np.max(abs(jets['values']-exact[0]))),gradient_linf=float(np.max(abs(jets['gradient']-exact[1]))),
                hessian_linf=float(np.max(abs(jets['hessian']-exact[2]))),vector_operator_linf=float(np.max(abs(actual_operator-exact_operator))))
            axis=(labels[:,3]==0)
            row.update(axis_vector_operator_linf=float(np.max(abs(actual_operator[axis]-exact_operator[axis]))),
                nonaxis_vector_operator_linf=float(np.max(abs(actual_operator[~axis]-exact_operator[~axis]))))
            # Independent scalar-polynomial inverse/projection convention:
            # factor-free residual rows recover their retained Fourier data.
            rng=np.random.default_rng(819)
            residual=rng.normal(size=g.coefficient_shape+(3,))
            row['residual_projection_roundtrip_linf']=float(np.max(abs(g.project(g.inverse_project(residual))-residual)))
            row['raw_focus_tau_linf']=float(np.max(abs(g.focus_constraint_values(c,scaled=False)))) if low_modes else None
            key=f'n{nt}-p{ne}-low{int(low_modes)}'
            arrays[key+'_values']=jets['values'];arrays[key+'_gradient']=jets['gradient'];arrays[key+'_hessian']=jets['hessian'];arrays[key+'_vector_operator']=actual_operator
            rows.append(row);print(json.dumps(row),flush=True)
    report=dict(status='manufactured-smooth-field-control-not-binary-convergence',rows=rows,
        interpretation='Cartesian components each use scalar Fourier axis order |m|; no cylindrical-component helicity rotation is applied. These exact polynomial controls check low-m axis jets, flat coupled vector operator, map chain rules, and physical-residual Fourier projection. A pass does not rule out puncture-corner truncation or inadequately enforced finite-resolution axis limits.',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(),ROOT/'python/hyperboloidal_prolate.py']})
    np.savez_compressed(output/'profiles.npz',**arrays)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run()
