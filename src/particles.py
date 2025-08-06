import numpy as np
from units import au
from aux import metric, unit_vector_from_spherical, rotation_from_z_to_n, list_of_coordinates
import fields
from scipy.integrate import solve_ivp
import tqdm
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
import functools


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


def compute_t_eval(par: Particle_parameters, fields_list: list[fields.plane_wave_field], t_max="auto", NT="auto"):
    field = fields_list[0]
    if t_max == "auto":
        t_max = (field.Nc + field.Nt) * field.T
    if NT == "auto":
        NT = 20
        d_tau = field.T / NT
    elif NT == 0:
        d_tau = t_max - par.t0
    else:
        d_tau = field.T / NT

    t_max += max([field.delay / (2 * np.pi) * field.T for field in fields_list])
    N = int((t_max - par.t0) / d_tau)
    t_eval = np.linspace(par.t0, t_max, N + 1, endpoint=True)
    return t_max, t_eval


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

    def run(self, fields_list: list[fields.plane_wave_field], t_max=None, t_eval=None):
        if t_max is None or t_eval is None:
            print("t_max or t_eval is not provided, using compute_t_eval")
            t_max, t_eval = compute_t_eval(self.parameters, fields_list)
        t_span = (self.tau0, t_max)
        self.integrate_particle(t_span, t_eval, fields_list)


def _simulate_single_particle(p, fields_list, t_max=None, t_eval=None):
    p.run(fields_list, t_max=t_max, t_eval=t_eval)
    return p


def simulate_ensemble_parallel(
    particles: list[Particle], fields_list: list[fields.plane_wave_field], t_max=None, t_eval=None, N_cores=None
):
    """
    Run simulation for all particles in parallel.
    """
    if N_cores is None:
        N_cores = cpu_count()
    print(f"Running in parallel using {N_cores} cores...")
    with Pool(processes=N_cores) as pool:
        partial_func = functools.partial(_simulate_single_particle, fields_list=fields_list, t_max=t_max, t_eval=t_eval)
        # imap_unordered gives results as they come in
        results = list(tqdm.tqdm(pool.imap(partial_func, particles), total=len(particles), desc="Simulating"))

    return results


def simulate_ensemble_serial(
    particles: list[Particle], fields_list: list[fields.plane_wave_field], t_max=None, t_eval=None
):
    """
    Run simulation for all particles (currently serial).
    """

    for p in tqdm.tqdm(particles, desc="Simulating ensemble progress"):
        p.run(fields_list, t_max=t_max, t_eval=t_eval)

    return particles


def plot_final_state(
    particles: list[Particle],
    coordinate: str = "p_x",
    scale: float = 1.0,
    marker_size: float = 2.0,
    marker_type: str = "o",
    x_label: str = "x",
    y_label: str = "z",
):
    """
    Plot the final state of the particles.

    Parameters:
        particles: list of Particle objects
        coordinate: coordinate to plot (px, py, pz)
        scale: scale factor for x and y coordinates
        marker_size: size of scatter plot markers
    """
    fig, ax = plt.subplots()
    # Get the coordinate names for x and y axes

    ax.set_xlabel(f"${x_label}_0$ [λ]")
    ax.set_ylabel(f"${y_label}_0$ [λ]")
    ax.set_aspect("equal")
    x_index = list_of_coordinates[x_label]
    y_index = list_of_coordinates[y_label]
    x = np.array([particle.y[x_index, 0] / scale for particle in particles])
    y = np.array([particle.y[y_index, 0] / scale for particle in particles])
    z = np.array([particle.y[list_of_coordinates[coordinate], -1] for particle in particles])
    scale_factor = np.max(np.abs(z))
    ax.set_title(f"max(${coordinate}$) = {scale_factor / (au.m_0 * au.c):.2e} [mc]")
    sc = plt.scatter(x, y, c=z / scale_factor, cmap="bwr", marker=marker_type, s=marker_size)
    plt.colorbar(sc, label=coordinate)
    plt.show()
    fig.savefig(f"final_state_{coordinate}.png")


def plot_coordinate_evolution(
    particles: list[Particle],
    coordinate: str = "p_x",
    number_of_particles: int = 100,
    first_particle: int = 0,
    t_eval: np.array = None,
    scale=1.0,
):
    """
    Plot the momentum evolution of the particles.

    Parameters:
        particles: list of Particle objects
        coordinate: coordinate to plot choices are (x, y, z, p_x, p_y, p_z)
        number_of_particles: number of particles to plot
        first_particle: index of the first particle to plot
        t_eval: time array
        scale: scale factor for the coordinate (needed only for x, y, z)
    """
    if coordinate in ["p_x", "p_y", "p_z"]:
        scale_string = " [mc]"
        scale = au.m_0 * au.c
    else:
        scale_string = " [λ]"

    fig, ax = plt.subplots()
    ax.set_xlabel(f"t [T]")
    ax.set_ylabel(f"${coordinate}$ {scale_string}")
    ax.set_title(f"time evolution of ${coordinate}$")
    coordinate_index = list_of_coordinates[coordinate]
    for i in range(number_of_particles):
        ax.plot(t_eval, particles[first_particle + i].y[coordinate_index, :] / scale)
    plt.show()
    fig.savefig(f"time_evolution_{coordinate}.png")
