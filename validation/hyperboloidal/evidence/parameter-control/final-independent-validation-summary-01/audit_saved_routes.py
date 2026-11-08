"""Explain dense report route distinctions using saved arrays only."""
import hashlib
import json
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent
base=out.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[];inputs={}
for level in ('middle','fine'):
    folder=base/f'final-constraints-{level}-01/standard-dense'
    inputs[str(folder/'report.json')]=sha(folder/'report.json')
    inputs[str(folder/'profiles.npz')]=sha(folder/'profiles.npz')
    report=json.loads((folder/'report.json').read_text())
    with np.load(folder/'profiles.npz',allow_pickle=False) as data:
        point=data['scan_points'];patch=data['scan_patches']
        all_positions=np.unique(point,axis=0)
        actual_positions=np.unique(point[patch=='auto'],axis=0)
        assert np.array_equal(all_positions,actual_positions)
        chosen=data['selected_indices']
        raw_index=int(np.argmax(abs(data['independent_H'][-1])))
        raw_scan_index=int(chosen[raw_index]);x=point[raw_scan_index]
        matching=np.flatnonzero(np.all(point==x,axis=1))
        auto_match=matching[patch[matching]=='auto']
        assert len(auto_match)==1
        auto_match=int(auto_match[0])
        active=data['selected_by_automatic_composite'][chosen]
        actual_selected=np.flatnonzero(active)
        max_actual_local=int(actual_selected[np.argmax(abs(data['independent_H'][-1,active]))])
        actual_scan_index=int(chosen[max_actual_local])
        actual_all=np.flatnonzero(patch=='auto')
        mandatory_H=int(actual_all[np.argmax(abs(data['selector_H'][actual_all]))])
        mandatory_M=int(actual_all[np.argmax(data['selector_M_norm'][actual_all])])
        assert mandatory_H in chosen and mandatory_M in chosen
        rows.append(dict(level=level,patch_records=len(point),distinct_positions=len(all_positions),
            auto_records=int(np.count_nonzero(patch=='auto')),
            every_distinct_position_has_auto_selector=True,
            raw_independent_H_maximum=dict(scan_index=raw_scan_index,
                xyz=x.tolist(),radius=float(np.linalg.norm(x)),
                patch=str(patch[raw_scan_index]),region=str(data['scan_regions'][raw_scan_index]),
                finest_H=float(data['independent_H'][-1,raw_index]),
                H_by_step=data['independent_H'][:,raw_index].tolist(),
                selector_H=float(data['selector_H'][raw_scan_index]),
                actual_route_at_same_location='shell because r >= 0.49',
                auto_scan_index=auto_match,auto_selector_H=float(data['selector_H'][auto_match]),
                auto_selector_M_norm=float(data['selector_M_norm'][auto_match]),
                auto_at_same_location_independently_observed=bool(auto_match in chosen)),
            actual_export_independent_H_maximum=dict(scan_index=actual_scan_index,
                xyz=point[actual_scan_index].tolist(),radius=float(np.linalg.norm(point[actual_scan_index])),
                region=str(data['scan_regions'][actual_scan_index]),
                H_by_step=data['independent_H'][:,max_actual_local].tolist(),
                finest_H=float(data['independent_H'][-1,max_actual_local]),
                selector_H=float(data['selector_H'][actual_scan_index])),
            mandatory_auto_H_index=mandatory_H,mandatory_auto_M_index=mandatory_M,
            independent_locations=len(chosen),independent_auto_routes=int(np.count_nonzero(active))))
runtime=base/'final-validation-runtime-01'
sources={str(runtime/'validation/hyperboloidal/scan_binary.py'):sha(runtime/'validation/hyperboloidal/scan_binary.py'),
         str(runtime/'python/hyperboloidal_binary_sampler.py'):sha(runtime/'python/hyperboloidal_binary_sampler.py')}
result=dict(status='verified-from-saved-arrays-no-new-physical-sampling',rows=rows,
    selection_rule='Append an auto-route selector at every distinct location; make the global auto H and M selector maxima mandatory independent FD checks; fill the remaining 12-location budget by alternating all-route H/M rankings with coordinate deduplication. Raw H_linf includes all selected routes; composite_selected_H_linf includes only selected routes labeled auto.',
    automatic_export_rule='Core for r<=.41, C6 total-field blend for .41<r<.49, shell for r>=.49. Explicit core/shell requests bypass this export routing.',
    limitation='No physical position was omitted from the actual-export selector scan. Independent ADM checks cover selected locations/routes only. The auto shell value at the excluded raw-core maximum is a selector result, not a new independent FD observation. The reported composite maximum remains a sampled diagnostic, not a global bound.',
    source_locations=dict(scan_binary=['81-102: distinct selection','138-151: every-position auto selectors and mandatory extrema','157-163: explicit versus auto independent observer route','182-192: raw versus composite maxima'],
        hyperboloidal_binary_sampler=['205-225: explicit override and C6 automatic routing']),
    input_sha256=inputs,source_sha256=sources,script_sha256=sha(__file__))
(out/'dense-route-clarification.json').write_text(json.dumps(result,indent=2)+'\n')
text='''# Dense raw and actual-export maxima

The larger raw Hamiltonian maximum is an intentionally forced **core-patch**
diagnostic, not the field selected by the C6 export at that coordinate.
For the middle archive it is at
`(-0.12561856035546187, 0.4832888938793854, 0.01799871976519617)`,
with radius `0.49967202399786675`. Because this exceeds the blend endpoint
`0.49`, the actual export uses the shell there. The raw independent core value
is `0.001632098665022051`; the stored automatic-shell selector at the identical
point is `1.8546904423036324e-6`. That shell value was not separately selected
for an independent FD check and must retain its selector label.

The actual-export selector has all 1,240 distinct coordinates in the dense
scan; none were removed. There are 2,608 records because explicit patch probes
and their automatic-export counterparts are retained separately. The largest
automatic H and M selector locations are mandatory independent ADM FD checks.
The remaining slots alternate the all-route rankings, deduplicating by physical
position, for a total of 12 independent locations. The raw reported maximum
uses all selected routes. `composite_selected_H_linf` uses only selected `auto`
routes, which produces the middle value `0.00026928411488460596`.

This distinction also occurs in the fine archive at the same outer-core
coordinate. Both original patch-control evidence and actual-export evidence
remain saved. The values describe the chosen finite sampled routes, not global
constraint bounds. No new sampling or runtime change was made for this audit.
'''
(out/'dense-route-clarification.md').write_text(text)
print(json.dumps(result,indent=2))
