"""Plot the matched fine core causal check using saved diagnostics only."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,default=Path(__file__).parent);a=ap.parse_args();root=a.evidence
old=np.load(root/'fine01/profiles.npz');new=np.load(root/'vector-fine-final/profiles.npz')
report=json.loads((root/'fine01/report.json').read_text());nphi=report['selection']['nphi'];npolar=16
nrad=len(new['points'])//(nphi*npolar)
x=new['points'].reshape(nrad,npolar,nphi,3)
r=np.linalg.norm(x[:,-1,0],axis=1);order=np.argsort(r)
fig,axes=plt.subplots(1,2,figsize=(10.4,4.4));fig.subplots_adjust(left=.08,right=.98,bottom=.20,top=.84,wspace=.29)
for label,values,color in [('Legacy vector basis',new['old_M_norm'],'#a56724'),('Constrained vector basis',new['new_M_norm'],'#236ca7')]:
    y=values.reshape(nrad,npolar,nphi).max(axis=(1,2))
    axes[0].semilogy(r[order],y[order],'-o',ms=3,lw=1.7,color=color,label=label)
axes[0].set_xlabel('Axis radius of radial row or midpoint')
axes[0].set_ylabel(r'Maximum physical $|M|_\gamma$')
axes[0].set_title('Same explicit-core row/midpoint probes',fontsize=11)
axes[0].legend(fontsize=8);axes[0].grid(True,which='both',alpha=.2)
for label,coeff,color in [('Legacy vector basis',old['modal_chebyshev_coefficients'],'#a56724'),('Constrained vector basis',new['modal_chebyshev_coefficients'],'#236ca7')]:
    # Signed cosine m=1 is index1 in the declared common real-Fourier order.
    mode=coeff[:,:,1,1:];spectrum=np.linalg.norm(mode,axis=(1,2))/np.linalg.norm(mode)
    axes[1].semilogy(np.arange(len(spectrum)),spectrum,'-',color=color,lw=1.7,label=label)
axes[1].set_xlabel('Radial Chebyshev order')
axes[1].set_ylabel('Normalized coefficient norm')
axes[1].set_title('m = 1 vector radial tail (basis dependent)',fontsize=11)
axes[1].grid(True,which='both',alpha=.2)
fig.suptitle('Controlled vector-basis correction on the same fine grid',fontsize=13)
fig.text(.5,.055,'Physical free data, scalar basis, hyperboloidal layer and grid are unchanged. Finite diagnostic probes are not global bounds.',ha='center',fontsize=8)
for ext in ('png','pdf'):fig.savefig(root/'vector-fine-final'/('causal-comparison.'+ext),dpi=170)
