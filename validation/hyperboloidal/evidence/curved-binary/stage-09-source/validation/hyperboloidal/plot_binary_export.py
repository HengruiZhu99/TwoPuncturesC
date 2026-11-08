"""Plot a matched refinement of saved smooth-export ADM observations."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plot(coarse, fine, output):
    records = []
    for directory in map(Path, (coarse, fine)):
        report = directory/'independent-validation-01/report.json'
        profiles = directory/'independent-validation-01/profiles.npz'
        metadata = json.loads(report.read_text())
        if metadata['archive_sha256'] != digest(directory/'solution.npz'):
            raise ValueError('validation and archive differ')
        with np.load(profiles, allow_pickle=False) as a:
            data = {key: np.array(a[key]) for key in a.files if key.startswith('physical_')}
        records.append((metadata, data, dict(archive=digest(directory/'solution.npz'),
                                            report=digest(report), profiles=digest(profiles))))
    configs = [r[0]['configuration'] for r in records]
    # Every setting except numerical resolution must agree.
    reduced = json.loads(json.dumps(configs))
    for cfg in reduced:
        for key in ('radial_points', 'polar_points', 'mmax', 'azimuth_points'):
            cfg['core'].pop(key, None)
        for key in ('radial_points', 'lmax'):
            cfg['shell'].pop(key, None)
    if reduced[0] != reduced[1]:
        raise ValueError('comparison changes more than spatial resolution')
    a = records[0][1]
    for key in ('physical_points', 'physical_region_labels', 'physical_steps', 'physical_actual_steps'):
        if not np.array_equal(a[key], records[1][1][key]):
            raise ValueError('observer locations or steps differ: '+key)
    mass = float(configs[0]['binary']['total_mass'])
    k = .10116863541976967  # Affine core map of the saved reference.
    centers = np.array([[-1., 0., 0.], [1., 0., 0.]])*k*mass*configs[0]['binary']['separation_over_mass']/2
    distance = np.min(np.linalg.norm(a['physical_points'][:,None]-centers[None], axis=-1), axis=1)
    inner = np.array([str(s).startswith('puncture-') for s in a['physical_region_labels']])
    radii = np.unique(np.round(distance[inner], 12))
    masks = [inner & (abs(distance-r)<2e-12) for r in radii]
    if any(mask.sum()!=6 for mask in masks):
        raise ValueError('expected three directions at each of two holes')
    finest = int(np.argmin(a['physical_steps']))
    curves = []
    for metadata, data, hashes in records:
        curves.append(dict(configuration=metadata['configuration'], hashes=hashes,
            M2_H=[float(mass**2*np.max(abs(data['physical_H'][finest,m]))) for m in masks],
            M2_Mnorm=[float(mass**2*np.max(data['physical_M_norm'][finest,m])) for m in masks]))
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
    fig, axes = plt.subplots(1,2,figsize=(10.5,4.7),sharex=True)
    for index, (curve, color, marker) in enumerate(zip(curves, ('#2864a8','#d05a22'), ('o','s'))):
        c,s=curve['configuration']['core'],curve['configuration']['shell']
        label=rf"Core ${c['radial_points']}\times{c['polar_points']}$, $m\leq{c['mmax']}$; shell $N_r={s['radial_points']}$, $\ell\leq{s['lmax']}$"
        for ax,key in zip(axes,('M2_H','M2_Mnorm')):
            ax.loglog(radii/(k*mass),curve[key],color=color,marker=marker,ms=4,lw=1.6,label=label)
    for ax in axes:
        ax.set_xlabel(r'Distance from puncture $\rho/(kM_0)$')
        ax.grid(True,which='both',alpha=.18)
    axes[0].set_ylabel(r'$M_0^2\max_{\rm sampled}|\mathcal{H}|$')
    axes[1].set_ylabel(r'$M_0^2\max_{\rm sampled}\sqrt{\gamma^{ij}\mathcal{M}_i\mathcal{M}_j}$')
    axes[0].set_title('Hamiltonian constraint');axes[1].set_title('Momentum constraint')
    fig.suptitle('Curved binary candidate: matched spatial refinement',y=.98,fontsize=13)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),frameon=False,ncol=1)
    fig.text(.5,.015,'Same free data and smooth export; 3 directions per hole. Independent FD4 observer; sampled maxima, not volume norms.',ha='center',fontsize=8.6)
    fig.subplots_adjust(left=.085,right=.98,bottom=.18,top=.70,wspace=.30)
    for suffix in ('.png','.pdf'):
        fig.savefig(output/('binary-export-refinement'+suffix),dpi=220)
    plt.close(fig)
    receipt=dict(status='two-resolution numerical evidence, not asymptotic-order or evolution qualification',
        script_sha256=digest(__file__),mass_scale='total input seed mass',M0=mass,k=k,
        coordinate='rho/(k*M0)',constraint_units='M0^2 times physical inverse-length-squared constraints',
        observer_base_step=float(a['physical_steps'][finest]),samples_per_radius=6,
        rho_over_kM=(radii/(k*mass)).tolist(),curves=curves)
    (output/'figure-provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coarse',type=Path,required=True)
    parser.add_argument('--fine',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    plot(args.coarse,args.fine,args.output)
