"""Physical Cartesian cusp control for the low-mode puncture representation.

No elliptic solution, symmetry assumption, or binary-acceptance claim enters
this test. The reference Hessian is differentiated directly in Cartesian
coordinates, independently of the prolate map and interpolation derivatives.
"""
import unittest
import numpy as np

from hyperboloidal_prolate import ProlatePunctureGrid


FOCAL_DISTANCE = .20233727083953934
TRANSVERSE_DIRECTION = np.array([0., 1., .37])
VECTOR_AMPLITUDE = np.array([1., .4, -.3])


def cartesian_cusp(points, b=FOCAL_DISTANCE):
    """W=a*(x-b)*(y+.37*z)/|x-b e_x| and its exact Cartesian Hessian."""
    delta = np.asarray(points)-np.array([b, 0., 0.])
    r = np.linalg.norm(delta, axis=-1)
    ex, transverse = np.eye(3)[0], TRANSVERSE_DIRECTION
    numerator = delta[:, 0]*(delta@transverse)
    first = (delta@transverse)[:, None]*ex+delta[:, 0, None]*transverse
    second = np.outer(ex, transverse)+np.outer(transverse, ex)
    inverse_gradient = -delta/r[:, None]**3
    inverse_hessian = (3*delta[:, :, None]*delta[:, None, :]/r[:, None, None]**5
                       -np.eye(3)/r[:, None, None]**3)
    value = numerator/r
    gradient = first/r[:, None]+numerator[:, None]*inverse_gradient
    hessian = (second/r[:, None, None]+numerator[:, None, None]*inverse_hessian
               +first[:, :, None]*inverse_gradient[:, None, :]
               +inverse_gradient[:, :, None]*first[:, None, :])
    # Flat Cartesian vector Laplacian, including grad(div W)/3.
    momentum = (np.trace(hessian, axis1=-2, axis2=-1)[:, None]*VECTOR_AMPLITUDE
                +np.einsum('nij,j->ni', hessian, VECTOR_AMPLITUDE)/3)
    return dict(value=value, gradient=gradient, hessian=hessian,
                momentum=momentum, radius=r, numerator=numerator)


def endpoint_row(nodes, value):
    """Independent polynomial endpoint evaluation through a Chebyshev solve.

    This avoids using the grid's private interpolation/constraint routines
    to impose the condition that those routines are later asked to report.
    """
    vandermonde = np.polynomial.chebyshev.chebvander(nodes, len(nodes)-1)
    at_endpoint = np.polynomial.chebyshev.chebvander(np.array([value]), len(nodes)-1)[0]
    return np.linalg.solve(vandermonde.T, at_endpoint)


def cusp_coefficients(grid):
    """Exact analytic nodal modal amplitudes plus a minimal focus lift.

    f=(x-b)y/r_plus is a pure cosine m=1 cusp. Its legacy q*P amplitude
    has a directional corner; multiplying P by D=(xi-eta)(xi+eta)
    removes that corner. The z term supplies the independent sine mode.
    """
    t, eta = np.meshgrid(grid.t, grid.eta, indexing='ij')
    xi = (1+t)/(1-t)
    if grid.constrained_low_modes:
        amplitude = np.sqrt(2)*grid.b*(xi*eta-1)*(xi+eta)/(1-t)
    else:
        amplitude = np.sqrt(2)*grid.b*(xi*eta-1)/((1-t)*(xi-eta))
    s, z = np.meshgrid(grid.radial_coordinate, grid.polar_coordinate, indexing='ij')
    inner = endpoint_row(2*grid.radial_coordinate-1, -1.)
    poles = np.array([endpoint_row(grid.polar_coordinate, side) for side in (-1., 1.)])
    raw_endpoint = np.einsum('i,qj,ij->q', inner, poles, amplitude)
    if grid.constrained_low_modes:
        # This degree-(1,1) lift enforces the two m=1 numerator values.
        # It preserves the represented space; it is not a projection used
        # to remove equations or create a nullspace in a nonlinear solve.
        amplitude -= (1-s)*((1-z)*raw_endpoint[0]+(1+z)*raw_endpoint[1])/2
    lifted_endpoint = np.einsum('i,qj,ij->q', inner, poles, amplitude)
    coefficients = np.zeros(grid.coefficient_shape+(3,))
    coefficients[:, :, grid.modes.index(1)] = amplitude[:, :, None]*VECTOR_AMPLITUDE
    coefficients[:, :, grid.modes.index(-1)] = .37*amplitude[:, :, None]*VECTOR_AMPLITUDE
    return coefficients, raw_endpoint, lifted_endpoint


def midpoint_points(grid):
    """Radial/polar midpoints far along both ordinary axes, away from foci."""
    s = (grid.radial_coordinate[:-1]+grid.radial_coordinate[1:])/2
    t = grid._radial_map(s)[0]
    axis_radius = grid.b*(1+t)/(1-t)
    t = t[(axis_radius > .30) & (axis_radius < .49)]
    z = grid.polar_coordinate[-4:]
    mid = (z[:-1]+z[1:])/2
    # Use both sides and a nonzero azimuth: all Cartesian components and
    # mixed derivatives contribute, without a spherical-only projection.
    eta = grid._polar_map(np.r_[-mid, mid, -1., 1.])[0]
    t, eta, phi = np.meshgrid(t, eta, np.array([.3, 1.1]), indexing='ij')
    return grid._forward(t, eta, phi).reshape(-1, 3)


def grid_for(nt, ne, constrained):
    return ProlatePunctureGrid(FOCAL_DISTANCE, transverse_radius=.5,
        radial_points=nt, polar_points=ne, mmax=1, azimuth_points=7,
        radial_stretch=.2, polar_stretch=2., focus_order=1,
        constrained_low_modes=constrained)


class AxisCuspTests(unittest.TestCase):
    def test_cartesian_reference_laplacian_and_mixed_vector_terms(self):
        points = np.array([[.34,.03,-.02],[-.43,.01,.04],[.23,-.012,.014]])
        reference = cartesian_cusp(points)
        # For the harmonic quadratic numerator u and f=u/r, Delta f=-4u/r^3.
        np.testing.assert_allclose(np.trace(reference['hessian'], axis1=-2, axis2=-1),
            -4*reference['numerator']/reference['radius']**3, rtol=3e-15, atol=2e-13)
        laplace_only = np.trace(reference['hessian'], axis1=-2, axis2=-1)[:,None]*VECTOR_AMPLITUDE
        self.assertGreater(np.max(abs(reference['momentum']-laplace_only)), .1)
        self.assertGreater(np.min(np.max(abs(reference['momentum']), axis=0)), .1)

    def test_focus_lift_satisfies_raw_numerator_conditions(self):
        grid = grid_for(24, 32, True)
        coefficients, before, after = cusp_coefficients(grid)
        self.assertLess(np.max(abs(after)), 3e-14)
        self.assertLess(np.max(abs(after)), max(3e-15, np.max(abs(before))*1e-7))
        # Raw, unnormalized focus conditions include both m=0 wedges and
        # both signed m=1 values. Unused modes are structurally zero here.
        self.assertLess(np.max(abs(grid.focus_constraint_values(coefficients, scaled=False))), 5e-13)

    def test_radial_midpoint_full_vector_operator_and_refinement(self):
        sizes = ((24,40),(32,40))
        grids = {(size,low):grid_for(*size,low) for size in sizes for low in (False,True)}
        # Identical physical points for both resolutions; include midpoints
        # from both grids so favorable collocation coincidences cannot pass.
        points = np.concatenate([midpoint_points(grids[(size,False)]) for size in sizes])
        exact = cartesian_cusp(points)
        errors = {}
        for size in sizes:
            for low in (False,True):
                grid = grids[(size,low)]
                coefficients,_,_ = cusp_coefficients(grid)
                jets = grid.sample(coefficients,points)
                h = jets['hessian']
                momentum = np.trace(h,axis1=-2,axis2=-1)+np.einsum('njij->ni',h)/3
                errors[size,low] = np.max(abs(momentum-exact['momentum']))
                if low:
                    self.assertLess(np.max(abs(grid.focus_constraint_values(coefficients,scaled=False))),5e-13)
                    self.assertLess(errors[size,low],errors[size,False]/50)
        # Absolute physical-operator accuracy and improvement with radial
        # refinement, independently of coefficient-tail normalization.
        self.assertLess(errors[(32,40),True],5e-5)
        self.assertLess(errors[(32,40),True],errors[(24,40),True]/10)


if __name__=='__main__':unittest.main(verbosity=2)
