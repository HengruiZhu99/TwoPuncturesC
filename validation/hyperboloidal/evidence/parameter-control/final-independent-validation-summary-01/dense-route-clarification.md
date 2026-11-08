# Dense raw and actual-export maxima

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
