import numpy as np
from units import au
from aux import metric, unit_vector_from_spherical, rotation_from_z_to_n, list_of_coordinates
import fields
from scipy.integrate import solve_ivp
import tqdm
import matplotlib.pyplot as plt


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


def lorentz_rhs(tau, y, fields_list: list[fields.plane_wave_field]):
    """
    Right-hand side of the Lorentz force equations for solve_ivp.

    y: state vector [x0, x1, x2, x3, p0, p1, p2, p3]
    tau: proper time (independent variable)
    field: an instance of plane_wave_field
    """
    x = y[:4]
    u = y[4:]

    F = np.zeros((4, 4))
    for field in fields_list:
        F += field.F_exact(x)
    dx_dtau = u
    du_dtau = au.e_0 * np.dot(F, u * metric)

    return np.concatenate((dx_dtau, du_dtau))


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
        self.y = np.concatenate(
            (
                np.array([au.c * self.tau0]),
                r,
                np.array([au.m_0 * au.c, 0.0, 0.0, 0.0]),
            )
        )

    def integrate_particle(self, t_span, t_eval, fields_list: list[fields.plane_wave_field]):
        """
        Solves the equations of motion for one particle.

        Returns:
            sol: scipy OdeResult with trajectory and momenta
        """

        sol = solve_ivp(
            fun=lambda tau, y: lorentz_rhs(tau, y, fields_list),
            t_span=t_span,
            y0=self.y,
            method="RK45",  #  'DOP853' for better accuracy
            rtol=1e-6,
            t_eval=t_eval,
            # atol=1e-6,
        )
        self.y = sol.y

    def run(self, fields_list: list[fields.plane_wave_field], t_max="auto", NT="auto"):
        field = fields_list[0]
        if t_max == "auto":
            t_max = (field.Nc + field.Nt) * field.T
        if NT == "auto":
            NT = 20
            d_tau = field.T / NT
        elif NT == 0:
            d_tau = t_max - self.tau0
        else:
            d_tau = field.T / NT

        t_max += max([field.delay / (2 * np.pi) * field.T for field in fields_list])
        N = int((t_max - self.tau0) / d_tau)
        t_eval = np.linspace(self.tau0, t_max, N + 1, endpoint=True)
        t_span = (self.tau0, t_max)
        self.integrate_particle(t_span, t_eval, fields_list)


def simulate_ensemble(particles: list[Particle], fields_list: list[fields.plane_wave_field], t_max="auto", NT="auto"):
    """
    Run simulation for all particles (currently serial).
    """

    for p in tqdm.tqdm(particles, desc="Simulating ensemble"):
        p.run(fields_list, t_max=t_max, NT=NT)

    return particles


def plot_final_state(
    particles: list[Particle],
    coordinate: str = "px",
    scale: float = 1.0,
):
    """
    Plot the final state of the particles.
    """
    fig, ax = plt.subplots()
    ax.set_xlabel(r"$x_0$ [$\lambda$]")
    ax.set_ylabel(r"$y_0$ [$\lambda$]")
    ax.set_aspect("equal")
    x = np.array([particle.y[1, 0] / scale for particle in particles])
    y = np.array([particle.y[2, 0] / scale for particle in particles])
    z = np.array([particle.y[list_of_coordinates[coordinate], -1] for particle in particles])
    sc = plt.scatter(x, y, c=z, cmap="bwr", marker=".", s=0.2)
    plt.colorbar(sc, label=coordinate)
    plt.show()
