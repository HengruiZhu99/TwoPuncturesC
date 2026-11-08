"""Matched export evidence from stored actual-sampler audits only."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,default=Path(__file__).parent);a=ap.parse_args();root=a.evidence
reports={k:json.loads((root/f'{k}01/report.json').read_text()) for k in ('coarse','fine')}
profiles={k:np.load(root/f'{k}01/profiles.npz') for k in reports}
fig,axes=plt.subplots(2,2,figsize=(10.6,7.6))
fig.subplots_adjust(left=.075,right=.985,bottom=.16,top=.89,hspace=.42,wspace=.20)
colors={'coarse':'#a56724','fine':'#236ca7'}
for column,(metric,title) in enumerate([('H_linf',r'$\max |H|$'),('M_norm_linf',r'$\max |M|_\gamma$')]):
    ax=axes[0,column]
    for resolution in reports:
        rows=reports[resolution]['old_switch_observer']['steps']
        for kind,style in [('hard','-'),('PU','--')]:
            rr=[v for v in rows if v['kind']==kind];x=[v['step'] for v in rr];y=[v['matched_only'][metric] for v in rr]
            ax.loglog(x,y,style+'o',color=colors[resolution],lw=1.7,ms=3,label=f'{resolution.capitalize()}, '+('hard switch' if kind=='hard' else 'C6 blend'))
    ax.set_xticks([2e-4,1e-4,5e-5,2.5e-5]);ax.set_xticklabels([r'$2\times10^{-4}$',r'$10^{-4}$',r'$5\times10^{-5}$',r'$2.5\times10^{-5}$'])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.invert_xaxis();ax.grid(True,which='both',alpha=.18);ax.set_xlabel('Cartesian observer spacing h')
    ax.set_title(title+' at r = 0.46',fontsize=11)
    if column==0:
        handles=[Line2D([0],[0],color=colors[resolution],lw=1.7,
                        linestyle='-' if kind=='hard' else '--',
                        label=f'{resolution.capitalize()}, '+('hard switch' if kind=='hard' else 'C6 blend'))
                 for resolution in reports for kind in ('hard','PU')]
        ax.legend(handles=handles,fontsize=8,loc='best',handlelength=3.8)
for column,(key,title) in enumerate([('band_H',r'$\max |H|$'),('band_M_norm',r'$\max |M|_\gamma$')]):
    ax=axes[1,column]
    for resolution,d in profiles.items():
        r=d['band_radii'];values=abs(d[key]).reshape(len(r),-1).max(axis=1)
        ax.semilogy(r,values,color=colors[resolution],label=resolution.capitalize()+(' broad angles' if column else ''),lw=1.6,ls='--' if column else '-')
        if column:
            narrow=np.load(root/f'{resolution}-axis01/profiles.npz')
            nr=np.round(np.linalg.norm(narrow['points'],axis=1),12)
            radii=np.unique(nr)
            peaks=np.array([narrow['M_norm'][nr==rr].max() for rr in radii])
            ax.semilogy(radii,peaks,color=colors[resolution],lw=2.2,label=resolution.capitalize()+' near axis')
            ir=int(np.argmax(narrow['M_norm']))
            axis_report=json.loads((root/f'{resolution}-axis01/report.json').read_text())
            ax.scatter(nr[ir],axis_report['independent'][-1]['M_norm_linf'],s=24,color=colors[resolution],zorder=5)
        count=reports[resolution]['endpoint_join_extrema_observer']['endpoint_points']+reports[resolution]['endpoint_join_extrema_observer']['join_points']
        points=d['observer_points'][count:];field='observer_H' if key=='band_H' else 'observer_M_norm'
        vals=abs(d[field][-1,count:]);ax.scatter(np.linalg.norm(points,axis=1),vals,s=13,color=colors[resolution],zorder=4)
    for radius in (.41,.49):ax.axvline(radius,color='.4',lw=.7,ls=':')
    ax.axvline(.45,color='.75',lw=.6,ls=':');ax.grid(True,which='both',alpha=.18)
    ax.set_xlabel('Compact coordinate radius r');ax.set_title(title+' in the blended overlap',fontsize=11)
    ax.legend(fontsize=7,loc='best')
fig.suptitle('Hard switch resolved; near-axis momentum layer remains',fontsize=13,y=.975)

fig.text(.5,.045,'Coarse: core 40 × 52, |m| ≤ 4; shell N36, ℓ ≤ 8.  Fine: core 56 × 72, |m| ≤ 6; shell N44, ℓ ≤ 10.',ha='center',fontsize=8)
fig.text(.5,.019,'Unscaled physical units. Bottom lines: jet selectors; peak dots: independent FD checks. Near-axis momentum improves only 1.52×; no global-convergence claim.',ha='center',fontsize=8)
for ext in ('png','pdf'):fig.savefig(root/f'actual-export-refinement.{ext}',dpi=175)
