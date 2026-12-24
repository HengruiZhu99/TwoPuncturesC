# Hyperboloidal BBH Eccentricity Reduction Control Loop

This module implements an evolution-in-the-loop orbital eccentricity reduction
workflow tailored to `TwoPuncturesC-hyp` hyperboloidal CTT initial data evolved
with `iris_foz4_hyp_bbh`. It leaves the evolution solver and CTT bulk equations
unchanged.

**Default loop.** The default control observable is the Bondi news $N_{22}$ at
$\mathscr{I}^+$ (`init` writes `observable: bondi-news` into the manifest unless the
campaign sets another; the `G10` campaign keeps `trajectory`, see below); the puncture trajectory is always analyzed as a cross-check.
The Slurm driver lives in `bbhk` under `tools/hyp_eccentricity_loop/` and pins the
controller files of this repository by SHA-256. Use the `scri_bondi_news.py` of
`bbhk` commit `4d1ce895a` or later (see the closed-loop result below).

## Method Summary

1. **Primary estimator (Habib, Scheel & Teukolsky, arXiv:2410.05531):**
   Exact Golub--Pereyra Variable Projection (VarPro) on $\dot{\Omega}(t)$ with
   centered time parametrization $\theta_m(t) = \omega_m(t - t_m) + \tfrac{1}{2}\dot{\omega}_m(t - t_m)^2$,
   optional spin-spin $2\bar{\alpha}(t)$ quadratures, chirp regularization
   ($\dot{\omega}_m = 0$ on windows $< 2.2\,T_r$, bounded $\dot{\omega}_m \in [0, 3\dot{\Omega}_{\rm RR,PN}]$
   on longer windows and sensitivity checks), full Gauss--Newton covariance
   propagation, and quadrature rotation to the control epoch $t_{\rm ref}$.
2. **Hyperboloidal cavity rejection (filter-$\Omega$-first):**
   On GW150914 hyperboloidal evolutions, a $T \approx 40\,M$ lapse-cavity line
   ($\omega \approx 6.8\,\bar{\Omega}$) rivals the $e \approx 0.014$ orbital line
   in raw $\dot{\Omega}(t)$. The primary pipeline therefore detrends and applies
   a zero-phase 4th-order SOS Butterworth low-pass filter (`padlen ~ 180 M`,
   protected passband gain $G(\omega_r) > 0.98$) to $\Omega(t)$ on the strict
   causal prefix $[t_{\rm pre}, t_{\rm end}]$ *before* differentiating to
   $\dot{\Omega}_{\rm filt}(t)$ and trimming $\ge 40\,M$ from the edges.
3. **Momentum control and 3.5PN ADM prior:**
   Controls physical signed Bowen--York momenta $(P_t, P_r)$ with dimensionless
   variables $\mathbf{x} = (P_t/P_*, P_r/P_*)$, $P_* = \mu_* D_0 \Omega_*$, and
   residual $F(\mathbf{x}) = (-C_s, -C_c) / (2\Omega_*\omega_*)$.
   The default analytic prior (`adm-3p5pn`) differentiates the 3.5PN ADM
   Hamiltonian `_pn_hamiltonian_total` at fixed canonical $L = r P_t$:
   $$\Delta P_r = -\frac{C_c}{B A}, \qquad \Delta P_t = +\frac{C_s\,\omega_H}{A B^2 r_0}$$
   with $A = H_{p_r p_r}$, $B = H_{rL}$, $K = H_{rr}|_L$, $\omega_H = \sqrt{AK}$.
   Alternatives `ramos-1pn` (arXiv:1810.00036 Eqs. 69--70) and `sxs-improved`
   (Buonanno et al. Eq. 78) remain available as selectable priors.
4. **Safeguarded Good-Broyden outer loop:**
   Reuses `SafeguardedBroyden` with strict fixed-basis secants (refitting the
   previous accepted trial on the exact same `basis_spec` and frozen
   normalization scales), step rejection/damping halving, a $35^\circ$
   residual-change phase-mismatch guard that flags an orthogonal probe column,
   and adaptive pilot duration ($1.75\,T_r$ while $e > 2\times 10^{-3}$,
   $2.5\,T_r$ near the target/floor). The matched-basis pair enters only the secant: on
   acceptance the residual that drives the next step is re-anchored to the new
   trial's full-window fit, rescaled to $(\Omega_*, \omega_*)$. A directional guard
   damps the secant, and falls back to the reference Jacobian, when the implied step
   rotates by more than $45^\circ$, flips $\det J$, or grows more than $3\times$;
   two consecutive trips set `probe_recommended`.
5. **Independent checks and diagnostics:**
   - Direct unfiltered $\Omega(t)$ VarPro, integrated phase $\Phi(t)$ VarPro,
     and legacy `fit_eccentricity_correction` separation fit.
   - Direct $\mathscr{I}^+$ Bondi-frame news frequency and Shaikh et al.
     (arXiv:2302.11257, arXiv:2507.08345) $e_{\rm gw}$ cross-check from
     `bondi_news.npz`/`csv`.
   - Step-zero `ah.csv`/`ah_akv.csv` charge gates recovering signed
     Cook--Whiting spin $\mathrm{sign}(\hat{\mathbf{p}}\cdot\hat{\mathbf{z}})\chi_{\rm CW}$
     without mixing `m_chr_akv`, `m_chr_cw`, and `m_chr_ih`.
   - Interior $\nabla K$ quadrupolar shear diagnostic
     $\mathcal{S}_{nn} = n^i n^j(K_{ij} - \tfrac{1}{3}\gamma_{ij} K)$ sampled
     from each solved `BinaryCTTSampler` archive.

## Key Modules & CLIs

- `python/hyperboloidal_evolution_diagnostics.py` — strict readers, restart deduplication, gates, signed AKV extraction, $\mathcal{S}_{nn}$.
- `python/hyperboloidal_eccentricity.py` — preprocessing, exact Golub--Pereyra VarPro, ensemble uncertainty, Bondi diagnostics.
- `python/hyperboloidal_orbit_control.py` — `adm-3p5pn`/`ramos-1pn`/`sxs-improved` priors, `OrbitEccentricityController`, JSON state persistence.
- `validation/hyperboloidal/analyze_eccentricity.py` — standalone analysis and single-step proposal CLI.
- `validation/hyperboloidal/control_binary_orbit.py` — `init`, `analyze-trial`, `propose`, `prepare-id`, `submit-slurm`.
- `validation/hyperboloidal/replay_sxs0305_head2head.py` — offline replay of the archived SXS:BBH:0305 trials through the real CLI (`--data-root`), with comparison tables and pass/fail checks.
- `validation/hyperboloidal/configurations/eccentricity_gw150914.json` — GW150914 `G10` Della `gpu-test` campaign config.
- `validation/hyperboloidal/configurations/eccentricity_gw150914_mid.json` — GW150914 `MID` (`np=11, fd_inner=36, sh=2, st=2`) `< 1e-3` campaign config.
- `bbhk/tools/hyp_eccentricity_loop/` — default self-chaining Slurm driver.
- `validation/hyperboloidal/hpc/della_ecc_{id_solve,evolve_leg,analyze,id_cpu,mid_evolve,mid_loop_step}.slurm` — earlier GW150914 Della templates, superseded by the driver above.

## Bondi News vs. Trajectory & `G10` vs. `MID` Findings

- **`G10` (`nr=9`) is unsuitable for sub-$10^{-3}$ eccentricity reduction:** by $t = 240\,M$, `G10` drifts $+0.020\,M$ above `MID` ($\Delta\Omega \approx -6\times 10^{-5}$, exceeding the $e = 10^{-3}$ frequency amplitude $4.4\times 10^{-5}$) and corrupts Bondi news $N_{22}$ at $\mathscr{I}^+$ by $14\text{--}23\%$ in $|N_{22}|$. Use the proven inspiraling `MID` grid (`--np 11 --fd_inner 36 --s_subdiv_hole 2 --s_subdiv_trans 2`).
- **Bondi news $N_{22}$ vs. strain $h_{22}$:** on archived GW150914 `MID` (`bondi_mid_1104`), $N_{22}$ ($u_B \ge 140\,M$) has $\sim 3\times$ weaker $40\,M$ lapse-cavity coupling than puncture trajectories (`cav/orb = 0.020` vs. `0.063`), matches filtered trajectory $\dot{\Omega}(t)$ to $\text{corr} = 0.988\text{--}0.991$ and $-1.5^\circ$ midpoint phase after shifting by the retarded lag $\Delta u_B = u_B - t_{\rm orb} \approx +32\,M$ (the joint clock/lag fixed point; the earlier $+25\,M$ was the unconverged seed), and yields clean Shaikh $e_{\rm gw}$ (`e_gw_news = 0.0132`). Raw integrated $h_{22}$ carries a complex DC/linear offset and requires `_detrend_complex_linear` before phase extraction.
- **Autonomous `MID` loop:** `della_ecc_mid_evolve.slurm` runs `build_v8_akv` (`2× A100`, `gpu-short`) and triggers `della_ecc_mid_loop_step.slurm` (CPU-only) on `DONE`, which extracts Bondi news via `scri_bondi_news.py`, runs `control_binary_orbit.py analyze-trial --require-akv` with side-by-side `trajectory` vs. `bondi-news` diagnostics, stops cleanly on convergence ($e < 10^{-3}$), rejection, or probe flags, or proposes, warm-starts the CTT ID solve onto `mid_coords.bin`, and submits the next evolution leg.

## Bondi-News Control: What Is Locked, and Why

The control residual is evaluated at $t_{\rm ref} = 0$, roughly $400\text{--}500\,M$ before the
middle of the fit window, so a $5\%$ error in $\omega_r$ rotates $(P_t, P_r)$ by more than
$20^\circ$. Two nuisance parameters are therefore frozen on the first accepted trial. They
are stored under `estimator_locks` in `controller_state.json` and `manifest.json`.

- **Radial frequency (`--omega-r-anchor auto|trajectory|pn|free`).** $\omega_r = \kappa\,\omega_r^{\rm 3.5PN}(\Omega_{\rm sec})$
  at the window midpoint. `auto` calibrates $\kappa$ from the trajectory if that fit is well
  resolved ($e \ge 5\times10^{-3}$, residual/amplitude $\le 0.25$, $\ge 1.2$ periods,
  $|\kappa - 1| \le 0.03$) and otherwise uses $\kappa = 1$. On SXS:BBH:0305 $\kappa = 0.9953$.
  Supply horizon masses (`target_masses`): with bare puncture masses the uncalibrated 3.5PN
  value is about $2\%$ high.
- **Retarded lag (`locked_bondi_lag_M`).** The clock rate and the lag feed back on each other,
  with $d(\text{lag}_{\rm out})/d(\text{lag}_{\rm in})$ rising from $0.25$ at $e \approx 10^{-2}$ to $0.95$ at
  $e \approx 10^{-3}$, so the lag is measurable only while $e$ is large. It is locked only if the
  iteration converged. Precedence: `--bondi-lag-M`, locked value, campaign `bondi_lag_M`,
  measurement. The clock rate is still measured on every trial, and the free lag is still
  reported as `lag_measured_M`.
- **Trajectory observable.** The reported $e$ and the secant keep the free-$\omega_r$ fit; only the
  re-anchored residual uses the anchored refit (`control_fit`). Re-anchoring to the free fit
  would import its $2\text{--}4\%$ trial-to-trial $\omega_r$ scatter into $P_r$.

With the `07156dbdd` extractor the static $N_{22}$ offset is $\sim 12.5\%$ of the rms and agrees to
$\sim 1\%$ across the archived trials; `4d1ce895a` reduces it to $\sim 1.5\%$. After removing it, a line near $\Omega$ remains. This line biases a free $\omega_r$ high. Extra $\Omega$/$2\Omega$ nuisance
columns are degenerate with the signal on these windows and made the trials less consistent,
so none are fitted. In synthetic $750\,M$ tests the line still changes the anchored amplitude by
up to $\sim 12\%$.

## Closed-Loop Result: SXS:BBH:0305

$D_0 = 11.5\,M$, `MID` grid, all loops forked from the same iter0. Trajectory $e$ uses the
fixed-$\omega_r$ fit (`trajectory_eccentricity.control_fit`); Bondi $e$ is given for the extractor
the runs used (`bbhk` `07156dbdd`) and for the current one (`4d1ce895a`).

| Trial | $P_t$ | $P_r$ | $e$ trajectory | $e$ news, `07156dbdd` | $e$ news, `4d1ce895a` |
|---|---|---|---|---|---|
| iter0 | 0.086720 | -6.120e-4 | 1.28e-2 | 1.15e-2 | 1.17e-2 |
| Bondi iter1 | 0.087093 | -3.581e-4 | 1.83e-3 | 2.27e-3 | 1.71e-3 |
| Bondi iter2 | 0.087043 | -4.096e-4 | 4.0e-4 | 3.2e-4 | 3.2e-4 |
| Trajectory iter1 | 0.087152 | -4.743e-4 | 4.38e-3 | 4.20e-3 | 3.98e-3 |
| Trajectory iter2 | 0.087059 | -4.143e-4 | 6.0e-4 | 7.8e-4 | 5.2e-4 |

Both loops reached $e < 10^{-3}$ in three evolutions including iter0 (about 33 A100-hours).

- **Extractor.** A linear fit $F = J(x - x_0)$ over all seven archived evolutions puts zero
  eccentricity at $(0.087045, -3.89\times10^{-4})$ for the trajectory. The news gives
  $(0.087035, -4.27\times10^{-4})$ with `07156dbdd`, a mismatch of $7\times10^{-4}$ in $e$, and
  $(0.087044, -3.88\times10^{-4})$ with `4d1ce895a`, a mismatch of $4\times10^{-5}$. The static
  $N_{22}$ offset falls from $12\%$ to $1.5\%$ of the rms, so it was an extraction artifact.
- **What was run.** The closed loop used `07156dbdd`. With `4d1ce895a` the controller has only been
  replayed on the archived evolutions; it reaches the same verdicts, with proposals
  $(0.087097, -3.12\times10^{-4})$ after iter0 and $(0.087049, -3.79\times10^{-4})$ after iter1.
- **Free trajectory fit near the floor.** The headline trajectory $e$ leaves $\omega_r$ free. At
  iter2 it drifts to $0.014$--$0.015$ against an expected $0.0185$ and reports $9$--$10\times10^{-4}$.
  Use `control_fit` there.
- **Scope.** One binary, one resolution, one shared iter0; the locked $\kappa$ comes from the iter0
  trajectory. This supports parity with trajectory control, not higher accuracy.

## Important Conventions

- `traj.csv` coordinates `x0..z1` are already inertial compact positions; never rotate by `phi` (`frame_.rotation_angle`).
- Evolution hole ordering (`ah0` at `-x`, `ah1` at `+x`) is opposite to `TwoPuncturesC-hyp` ID ordering (`Hole 0` at `+x`, `Hole 1` at `-x`).
- `_pn_hamiltonian_total` uses `pr_inward = -p_r_outward`.
- Keep symmetric puncture centers `(±D/2, 0, 0)` until the exporter `b_compact` computation is generalized for asymmetric COM offsets.
