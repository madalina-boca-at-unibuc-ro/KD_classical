import numpy as np
from units import au
from aux import metric, four_dot, unit_vector_from_spherical, rotation_from_z_to_n
import fields
from scipy.integrate import solve_ivp


def random_point_in_disk(R):
    """
    Generate a random point uniformly distributed inside a disk of radius R, in the plane z=0.

    Returns:
        r : the position vector of the point
    """
    theta = 2 * np.pi * np.random.rand()  # uniform angle
    r = R * np.sqrt(np.random.rand())  # sqrt ensures uniform density

    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return np.array([x, y, 0.0])


class Particle_parameters:
    """Parameters for a particle."""

    def __init__(self, R0=1.0, t0=0.0, theta0=0.0, phi0=0.0):
        self.R0 = R0
        self.t0 = t0
        self.theta0 = theta0 * np.pi
        self.phi0 = phi0 * np.pi


def lorentz_rhs(tau, y, field):
    """
    Right-hand side of the Lorentz force equations for solve_ivp.

    y: state vector [x0, x1, x2, x3, p0, p1, p2, p3]
    tau: proper time (independent variable)
    field: an instance of plane_wave_field
    """
    x = y[:4]
    p = y[4:]

    m = au.m_0
    q = au.e_0

    F = field.F_exact(x)
    dx_dtau = p / m
    dp_dtau = np.array([q * np.sum(F[mu, :] * metric * dx_dtau) for mu in range(4)])

    return np.concatenate((dx_dtau, dp_dtau))


class Particle:
    """
    Represents a single particle with position and momentum.
    """

    def __init__(self, parameters: Particle_parameters):
        n = unit_vector_from_spherical(parameters.theta0, parameters.phi0)
        r = random_point_in_disk(parameters.R0)
        R = rotation_from_z_to_n(n)
        r = R.apply(r)
        self.tau0 = parameters.t0
        self.x0 = np.concatenate(([au.c * self.tau0], r))
        self.p0 = np.array([au.m_0 * au.c, 0.0, 0.0, 0.0])
        self.tau = self.tau0
        self.x = self.x0.copy()
        self.p = self.p0.copy()
        self.history = None  # Optional: to store trajectory
        self._history_index = 0

    def integrate_particle(self, d_tau, field: fields.plane_wave_field):
        """
        Solves the equations of motion for one particle.

        Returns:
            sol: scipy OdeResult with trajectory and momenta
        """
        y0 = np.concatenate((self.x, self.p))

        sol = solve_ivp(
            fun=lambda tau, y: lorentz_rhs(tau, y, field),
            t_span=(self.tau, self.tau + d_tau),
            y0=y0,
            method="DOP853",  #  'DOP853' for better accuracy
            rtol=1e-9,
            atol=1e-9,
        )

        self.x = sol.y[:4, -1].copy()
        self.p = sol.y[4:, -1].copy()
        self.tau = self.tau + d_tau

    def run(self, field, t_max=None, dt=None):
        if t_max is None:
            t_max = (field.Nc + field.Nt) * field.T
        if dt is None:
            dt = field.T / 20

        N = int((t_max - self.tau0) / dt)
        self.history = np.zeros((N, 9))
        self._history_index = 1
        self.history[0] = np.concatenate(([self.tau], self.x, self.p))
        for _ in range(1, N):
            self.integrate_particle(dt, field)
            self.history[self._history_index] = np.concatenate(
                ([self.tau], self.x, self.p)
            )
            self._history_index += 1


def simulate_ensemble(particles: list[Particle], field, t_max=None, dt=None):
    """
    Run simulation for all particles (currently serial).
    """

    for p in particles:
        p.run(field, t_max=t_max, dt=dt)

    return particles
