"""Independent SciPy-harmonic expansion and metric-derivative consistency.

Saved L20 native trial, no new flow or geometry modifications. All coordinates
and derivatives Cartesian; radial surface angular derivatives analytic.
"""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3];out=Path(__file__).resolve().parent
run=root/'build-hyperboloidal/parameter-control/fine-angular-l20-n24-01'
ctx=json.loads((run/'context.json').read_text());sys.path.insert(0,ctx['source_snapshot'])
import hyperboloidal_hispid as hispid
native=Path(ctx['native_seed_library']);metadata=json.loads((Path(ctx['source_snapshot']).parent/'report.json').read_text())
hispid.build_bridge=lambda **kw:(native,metadata['bridge_source_sha256'])
from hyperboloidal_binary_sampler import BinaryCTTSampler
from hyperboloidal_grid import _real_harmonics
sampler=BinaryCTTSampler.from_archive(ctx['solution']);d=json.loads((run/'hole-0.last_trial.json').read_text())
th=np.array(d['theta']);ph=np.array(d['phi']);qw=np.array(d['weights']);lmax=len(d['a0'])-1
modes,Y,Yt,Yp=_real_harmonics(lmax,th,ph);ell=np.array([l for l,m in modes]);orders=np.array([m for l,m in modes]);c=np.array([d['a0'][l] if m==0 else (-1.)**abs(m)*d['ac' if m>0 else 'as'][l*(lmax+1)+abs(m)] for l,m in modes])
Ytt=-ell*(ell+1)*Y-Yt/np.tan(th[:,None])+orders**2*Y/np.sin(th[:,None])**2
Ytp=np.zeros_like(Y)
for j,(l,m) in enumerate(modes):
    if m:Ytp[:,j]=-m*Yt[:,modes.index((l,-m))]
r=Y@c;rt=Yt@c;rp=Yp@c;rtt=Ytt@c;rtp=Ytp@c;rpp=-(Y*orders**2)@c
n=np.array([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]).T
et=np.array([np.cos(th)*np.cos(ph),np.cos(th)*np.sin(ph),-np.sin(th)]).T
ep=np.array([-np.sin(ph),np.cos(ph),np.zeros_like(ph)]).T
outer=lambda a,b:a[:,:,None]*b[:,None,:]
gS=rt[:,None]*et+(rp/np.sin(th))[:,None]*ep
hS=rtt[:,None,None]*outer(et,et)+(rt/np.tan(th)+rpp/np.sin(th)**2)[:,None,None]*outer(ep,ep)
hS+=(rtp/np.sin(th)-rp*np.cos(th)/np.sin(th)**2)[:,None,None]*(outer(et,ep)+outer(ep,et))
gradF=n-gS/r[:,None];hessF=(np.eye(3)-outer(n,n))/r[:,None,None]-(hS-outer(n,gS)-outer(gS,n))/r[:,None,None]**2
center=np.array(sampler.free_data.punctures[0]['center']);x=center+r[:,None]*n
geom=sampler.physical(x);gamma=geom['gamma'];K=geom['K_cov'];inv=np.linalg.inv(gamma)
up=np.einsum('nij,nj->ni',inv,gradF);norm=np.sqrt(np.einsum('ni,ni->n',up,gradF))
def expansion(dg):
    Gamma=np.zeros((len(x),3,3,3))
    for i in range(3):
      for j in range(3):
       for k in range(3):
        for a in range(3):Gamma[:,i,j,k]+=.5*inv[:,i,a]*(dg[:,a,k,j]+dg[:,a,j,k]-dg[:,j,k,a])
    cov=hessF-np.einsum('nkij,nk->nij',Gamma,gradF)
    return np.einsum('nij,nij->n',inv,cov)/norm-np.einsum('ni,nj,nij->n',up,up,cov)/norm**3+np.einsum('ni,nj,nij->n',up,up,K)/norm**2-np.einsum('nij,nij->n',inv,K)
xt=rt[:,None]*n+r[:,None]*et;xp=rp[:,None]*n+(r*np.sin(th))[:,None]*ep
gt=np.einsum('ni,nij,nj->n',xt,gamma,xt);gp=np.einsum('ni,nij,nj->n',xp,gamma,xp);gtp=np.einsum('ni,nij,nj->n',xt,gamma,xp)
da=qw*np.sqrt(gt*gp-gtp**2)/np.sin(th);H=expansion(geom['dgamma']);nativeH=np.array(d['flow_source'])/norm
def stat(h):
 i=np.argmax(abs(h));return dict(rms=float(np.sqrt(sum(da*h*h)/sum(da))),linf=float(max(abs(h))),maximum_xyz=x[i].tolist(),maximum_theta=float(th[i]),maximum_phi=float(ph[i]))
report=dict(native_reported_rms=d['expansion_rms'],independent=stat(H),native_independent_difference_linf=float(max(abs(H-nativeH))),area=float(sum(da)),metric_FD=[],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
arrays=dict(points=x,H=H,native_H=nativeH,weights=da)
for step in (8e-7,4e-7,2e-7):
 dg=np.empty_like(geom['dgamma'])
 for axis in range(3):
  vals=[]
  for factor in (-2,-1,1,2):
   p=x.copy();p[:,axis]+=factor*step;vals.append(sampler.physical(p)['gamma'])
  dg[:,:,:,axis]=(vals[0]-8*vals[1]+8*vals[2]-vals[3])/(12*step)
 hf=expansion(dg);report['metric_FD'].append(dict(step=step,**stat(hf),difference_from_analytic_linf=float(max(abs(hf-H)))))
 arrays['H_fd_'+str(step)]=hf
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(out/'profiles.npz',**arrays);print(json.dumps(report,indent=2),flush=True)
