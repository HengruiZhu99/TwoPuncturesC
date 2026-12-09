"""Initial-data controls outside the unchanged curved CTT equations.

The binary reference scale fixes positions and PN momenta. Independent seed
mass/spin overrides change elliptic free data without rescaling the layer.
The generic controller uses dimensionless parameters/residuals and the full
good-Broyden secant update, including after damped or bounded steps.
"""
from copy import deepcopy
import numpy as np


def binary_seed_data(configuration):
    """Return seeds, physical orbital momenta, and explicit input metadata.

    With no seed_parameters block this follows the original construction
    exactly. Overrides are physical free-data changes, not an analytic-split
    equivalence or a coordinate/gauge transformation.
    """
    from hyperboloidal_hispid import KerrHole, equal_aligned_quasicircular
    holes, orbit = equal_aligned_quasicircular(**configuration.get('binary', {}))
    momentum = np.array([orbit['radial_momentum'], orbit['tangential_momentum'], 0.])
    momenta = np.array([momentum, -momentum])
    control = configuration.get('seed_parameters')
    if control is None:
        return holes, momenta, orbit
    if not isinstance(control, dict):
        raise ValueError('seed_parameters must be a mapping')
    unknown = set(control)-{'masses', 'dimensionless_spins', 'spins', 'orbital_momenta'}
    if unknown:
        raise ValueError(f'unknown seed_parameters: {sorted(unknown)}')
    if 'spins' in control and 'dimensionless_spins' in control:
        raise ValueError('specify at most one of spins or dimensionless_spins in seed_parameters')
    masses = np.asarray(control.get('masses', [h.mass for h in holes]), dtype=float)
    if 'spins' in control:
        phys_spins = np.asarray(control['spins'], dtype=float)
        if phys_spins.shape != (2, 3) or not np.all(np.isfinite(phys_spins)):
            raise ValueError('require finite spins[2,3]')
        spins = phys_spins / (masses[:, None] ** 2)
    else:
        spins = np.asarray(control.get('dimensionless_spins',
                           [np.asarray(h.spin)/h.mass**2 for h in holes]), dtype=float)
        phys_spins = (masses[:, None] ** 2) * spins
    momenta = np.asarray(control.get('orbital_momenta', momenta), dtype=float)
    if masses.shape != (2,) or spins.shape != (2, 3) or momenta.shape != (2, 3):
        raise ValueError('require masses[2], dimensionless_spins[2,3], orbital_momenta[2,3]')
    if any(not np.all(np.isfinite(a)) for a in (masses, spins, momenta)):
        raise ValueError('seed_parameters must be finite')
    if np.any(masses <= 0) or np.any(np.linalg.norm(spins, axis=1) >= 1):
        raise ValueError('require positive seed masses and subextremal dimensionless spins')
    holes = tuple(KerrHole(float(m), h.center, tuple(S),
                           tuple(p/np.sqrt(m*m+float(p@p))))
                  for h, m, S, p in zip(holes, masses, phys_spins, momenta))
    reference_mass = orbit['total_rest_seed_mass']
    orbit = dict(orbit, reference_mass_scale=reference_mass,
        total_rest_seed_mass=float(np.sum(masses)),
        seed_masses=masses.tolist(), seed_dimensionless_spins=spins.tolist(),
        physical_orbital_momenta=momenta.tolist(),
        input_orbital_angular_momentum_vector=np.sum(
            np.cross(np.array([h.center for h in holes]), momenta), axis=0).tolist(),
        input_spin_angular_momentum_vector=np.sum(np.array([h.spin for h in holes]), axis=0).tolist(),
        parameter_control='independent seed parameters; reference positions, layer and slicing unchanged',
        calibration='measured charges and controller acceptance are recorded separately')
    orbit['pn_reference_chi'] = orbit.pop('chi_seed')
    orbit['pn_reference_velocity'] = orbit.pop('velocity')
    orbit['separation_over_reference_mass'] = orbit.pop('separation_over_mass')
    orbit['separation_over_seed_mass_sum'] = orbit['separation']/float(np.sum(masses))
    orbit['pn_reference_radial_momentum'] = orbit.pop('radial_momentum')
    orbit['pn_reference_tangential_momentum'] = orbit.pop('tangential_momentum')
    # Historical scalar labels refer to z components; retain their meaning.
    orbit['input_orbital_angular_momentum'] = orbit['input_orbital_angular_momentum_vector'][2]
    orbit['input_spin_angular_momentum'] = orbit['input_spin_angular_momentum_vector'][2]
    orbit['input_total_angular_momentum'] = (orbit['input_orbital_angular_momentum']+
                                           orbit['input_spin_angular_momentum'])
    return holes, momenta, orbit


def aligned_parameters(configuration, target_mass=0.5):
    """Dimensionless independent (mA/Mtarget,mB/Mtarget,chiAz,chiBz)."""
    holes, _, _ = binary_seed_data(configuration)
    if not np.isfinite(target_mass) or target_mass <= 0:
        raise ValueError('positive target mass required')
    chi = np.array([h.spin for h in holes])/np.array([h.mass for h in holes])[:, None]**2
    if np.max(abs(chi[:, :2])) > 1e-14:
        raise ValueError('aligned controller requires aligned seed spins')
    return np.r_[[h.mass/target_mass for h in holes], chi[:, 2]]


def aligned_configuration(configuration, parameters, target_mass=0.5):
    """Change four seed inputs; retain physical positions and orbital momenta."""
    x = np.asarray(parameters, dtype=float)
    if x.shape != (4,) or not np.all(np.isfinite(x)) or target_mass <= 0:
        raise ValueError('four finite aligned parameters and positive mass required')
    _, momenta, _ = binary_seed_data(configuration)
    out = deepcopy(configuration)
    out['seed_parameters'] = dict(masses=(target_mass*x[:2]).tolist(),
        dimensionless_spins=[[0., 0., float(s)] for s in x[2:]],
        orbital_momenta=momenta.tolist())
    binary_seed_data(out)  # validate before a nonlinear solve is dispatched
    return out


class SafeguardedBroyden:
    """A square dimensionless control system with bounded, accepted steps.

    Measurements must already have passed geometry/accuracy checks. Rejected
    or invalid evaluations do not alter the accepted Jacobian or state.
    Rank loss raises rather than silently dropping a physical target.
    """
    def __init__(self, parameters, residual, jacobian, lower, upper,
                 trust_radius=.15, rank_tolerance=1e-10):
        self.x = np.array(parameters, dtype=float, copy=True)
        self.f = np.array(residual, dtype=float, copy=True)
        self.J = np.array(jacobian, dtype=float, copy=True)
        self.lower, self.upper = np.array(lower, dtype=float), np.array(upper, dtype=float)
        n = self.x.size
        if (self.x.shape != (n,) or self.f.shape != (n,) or self.J.shape != (n,n)
                or self.lower.shape != (n,) or self.upper.shape != (n,)):
            raise ValueError('matching vector and square Jacobian shapes required')
        if any(not np.all(np.isfinite(a)) for a in (self.x,self.f,self.J,self.lower,self.upper)):
            raise ValueError('finite control state required')
        if np.any(self.x <= self.lower) or np.any(self.x >= self.upper):
            raise ValueError('initial parameters must be strictly within bounds')
        if not np.isfinite(trust_radius) or trust_radius <= 0 or not 0 < rank_tolerance < 1:
            raise ValueError('invalid trust radius or rank tolerance')
        self.trust_radius = float(trust_radius)
        self.rank_tolerance = float(rank_tolerance)
        self.accepted_steps = 0

    def propose(self, damping=1.):
        if not 0 < damping <= 1:
            raise ValueError('damping must lie in (0,1]')
        singular = np.linalg.svd(self.J, compute_uv=False)
        if singular[0] == 0 or singular[-1] <= self.rank_tolerance*singular[0]:
            raise ValueError('control Jacobian is rank deficient; targets are not independently resolved')
        step = np.linalg.solve(self.J, -self.f)
        fraction = min(1., self.trust_radius/max(np.max(abs(step)), 1e-300))
        positive, negative = step > 0, step < 0
        if np.any(positive):
            fraction = min(fraction, float(np.min(.8*(self.upper-self.x)[positive]/step[positive])))
        if np.any(negative):
            fraction = min(fraction, float(np.min(.8*(self.lower-self.x)[negative]/step[negative])))
        fraction *= float(damping)
        candidate = self.x+fraction*step
        return dict(parameters=candidate, step=candidate-self.x, fraction=fraction,
                    condition_number=float(singular[0]/singular[-1]))

    def accept(self, parameters, residual):
        x, f = np.asarray(parameters, dtype=float), np.asarray(residual, dtype=float)
        if x.shape != self.x.shape or f.shape != self.f.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(f)):
            raise ValueError('finite matching trial state required')
        if np.any(x <= self.lower) or np.any(x >= self.upper):
            raise ValueError('trial parameters outside control bounds')
        if np.linalg.norm(f) >= np.linalg.norm(self.f):
            return False
        step, delta = x-self.x, f-self.f
        denominator = float(step@step)
        if denominator <= np.finfo(float).eps**2*max(1., float(self.x@self.x)):
            raise ValueError('control step too small for a resolved secant')
        # General good-Broyden update: valid for damping/bounds/line search.
        self.J += np.outer(delta-self.J@step, step)/denominator
        self.x, self.f = x.copy(), f.copy()
        self.accepted_steps += 1
        return True

    def record(self):
        return dict(parameters=self.x.tolist(), residual=self.f.tolist(),
                    jacobian=self.J.tolist(), accepted_steps=self.accepted_steps,
                    trust_radius=self.trust_radius, lower=self.lower.tolist(), upper=self.upper.tolist())


def horizon_control_residual(report, target_mass=0.5, target_spin=.7,
                             expansion_tolerance=1e-8, transverse_tolerance=1e-5):
    """Validate TWO complete measurements before making a control residual.

    Mass uses the built-in coordinate-rotation-spin Christodoulou convention.
    Each hole is measured independently. Transverse spin is monitored, never
    discarded by symmetry averaging; a failed monitor stops this aligned loop.
    """
    if not np.isfinite(target_mass) or target_mass <= 0 or not abs(target_spin) < 1:
        raise ValueError('positive target mass and subextremal target spin required')
    if report.get('source_changes'):
        raise ValueError('finder source changed during measurement')
    holes = report.get('horizons', [])
    if len(holes) != 2 or sorted(h.get('hole_index') for h in holes) != [0,1]:
        raise ValueError('exactly two independently measured component horizons required')
    holes = sorted(holes, key=lambda h:h['hole_index'])
    masses, spins = [], []
    for h in holes:
        if not h.get('found') or not h.get('complete_surface') or h.get('status') != 'found':
            raise ValueError('unconverged or incomplete horizon cannot control physical parameters')
        mass, spin = h.get('mass'), np.asarray(h.get('spin'), dtype=float)
        rms = h.get('expansion_rms')
        if (mass is None or not np.isfinite(mass) or mass <= 0 or spin.shape != (3,)
                or not np.all(np.isfinite(spin)) or rms is None or not np.isfinite(rms)
                or not 0 <= rms <= expansion_tolerance):
            raise ValueError('invalid horizon charge or excessive expansion residual')
        masses.append(mass);spins.append(spin/mass**2)
    masses, spins = np.asarray(masses), np.asarray(spins)
    if np.max(abs(spins[:, :2])) > transverse_tolerance:
        raise ValueError('transverse horizon spin exceeds aligned-control monitor')
    return np.r_[masses/target_mass-1, spins[:,2]-target_spin], dict(
        masses=masses.tolist(), dimensionless_spin_vectors=spins.tolist(),
        total_horizon_mass=float(np.sum(masses)),
        transverse_spin_linf=float(np.max(abs(spins[:, :2]))),
        spin_convention='built-in coordinate rotations about fixed puncture centers; not AKV')


def fixed_reporting_units(mass_unit=1.0):
    """Fixed units, never a renormalization by the current measured masses.

    Native units use M_0 = 1, L = 3 M_0.
    """
    if not np.isfinite(mass_unit) or mass_unit <= 0:
        raise ValueError('positive finite fixed mass unit required')
    return dict(mass_unit_code=float(mass_unit),
        mass_length_momentum_factor=float(1/mass_unit),
        area_angular_momentum_factor=float(1/mass_unit**2),
        normalization='fixed reference mass; never the trial measured horizon-mass sum')


def akv_horizon_control_residual(report, target_mass=0.5, target_spin=.7,
                                expansion_tolerance=1e-8, axis_tolerance=1e-3,
                                orientation=(0.,0.,1.), mass_unit=1.0):
    """Control the signed scalar AKV charge and its own Christodoulou mass.

    The embedded pole axis is monitored separately. It is not used to project
    the scalar spin into a Cartesian component or to form the mass.
    """
    units=fixed_reporting_units(mass_unit)
    if (not np.isfinite(target_mass) or target_mass<=0 or
            not np.isfinite(target_spin) or abs(target_spin)>=1 or
            not np.isfinite(axis_tolerance) or not 0<axis_tolerance<np.pi/2):
        raise ValueError('finite physical AKV targets and axis tolerance required')
    reference=np.asarray(orientation,dtype=float)
    if reference.shape!=(3,) or not np.all(np.isfinite(reference)) or np.linalg.norm(reference)==0:
        raise ValueError('finite nonzero reference orientation required')
    reference=reference/np.linalg.norm(reference)
    if report.get('spin_definition')!='cook-whiting-akv':
        raise ValueError('Cook-Whiting AKV measurements required; coordinate spins cannot enter this control')
    if report.get('source_changes') or report.get('akv_source_changes'):
        raise ValueError('measurement source changed during AKV observation')
    if report.get('units')!=units:
        raise ValueError('AKV report must use the same fixed reporting units')
    holes=report.get('horizons',[])
    if len(holes)!=2 or sorted(h.get('hole_index') for h in holes)!=[0,1]:
        raise ValueError('exactly two independently measured AKV horizons required')
    masses=[];spins=[];areas=[];axes=[];tilts=[]
    for hole in sorted(holes,key=lambda h:h['hole_index']):
        rms=hole.get('expansion_rms')
        if (not hole.get('found') or not hole.get('complete_surface') or hole.get('status')!='found'
                or rms is None or not np.isfinite(rms) or not 0<=rms<=expansion_tolerance):
            raise ValueError('complete converged FastFlow surface required for AKV control')
        akv=hole.get('akv',{})
        if akv.get('qualified') is not True:
            raise ValueError('unqualified or degenerate AKV cannot control parameters')
        area=akv.get('area');spin=akv.get('signed_spin');mass=akv.get('christodoulou_mass')
        if (any(v is None or not np.isfinite(v) for v in (area,spin,mass)) or area<=0 or mass<=0):
            raise ValueError('finite AKV area, signed spin and mass required')
        expected_mass=np.sqrt(area/(16*np.pi)+4*np.pi*spin**2/area)
        for actual,expected in ((mass,expected_mass),(hole.get('mass'),mass),
                                (hole.get('signed_spin'),spin),(hole.get('area'),area)):
            if actual is None or not np.isfinite(actual) or not np.isclose(actual,expected,rtol=1e-12,atol=0):
                raise ValueError('AKV spin and area must consistently determine the Christodoulou mass')
        axis=np.asarray(akv.get('pole_axis'),dtype=float)
        if axis.shape!=(3,) or not np.all(np.isfinite(axis)) or not np.isclose(np.linalg.norm(axis),1,atol=1e-10,rtol=0):
            raise ValueError('qualified unit AKV pole axis required')
        tilt=float(np.arccos(np.clip(axis@reference,-1,1)))
        if tilt>axis_tolerance:
            raise ValueError('AKV pole-axis tilt exceeds aligned-control monitor')
        masses.append(mass);spins.append(spin);areas.append(area);axes.append(axis.tolist());tilts.append(tilt)
    masses=np.asarray(masses);spins=np.asarray(spins);areas=np.asarray(areas)
    chi=spins/masses**2
    return np.r_[masses/target_mass-1,chi-target_spin],dict(
        masses=masses.tolist(),signed_spins=spins.tolist(),areas=areas.tolist(),
        dimensionless_spins=chi.tolist(),pole_axes=axes,axis_tilt_radians=tilts,
        total_horizon_mass=float(np.sum(masses)),spin_convention='cook-whiting-akv signed scalar',
        units=units,reported_masses=(masses/mass_unit).tolist(),
        reported_signed_spins=(spins/mass_unit**2).tolist(),
        reported_areas=(areas/mass_unit**2).tolist(),
        reported_total_horizon_mass=float(np.sum(masses)/mass_unit))
