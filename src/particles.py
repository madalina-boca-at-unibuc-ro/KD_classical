"""
Particle dynamics simulation module for electromagnetic fields.

This module provides classes and functions for simulating the motion of charged
particles in electromagnetic fields using both Lorentz force and ponderomotive
force descriptions.

Key components:
- Particle: Individual particle class with position and momentum
- lorentz_rhs: Right-hand side of Lorentz force equations
- ponderomotive_rhs: Right-hand side of ponderomotive force equations
- simulate_ensemble_parallel: Parallel ensemble simulation
- plot_final_state: Visualization of final particle states
- plot_coordinate_evolution: Time evolution plotting

"""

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

    Uses the non-uniform radial distribution to ensure uniform distribution in the disk:
    1. Generate random angle θ ∈ [0, 2π]
    2. Generate random radius r ∈ [0, R] with √r distribution for uniform density

    Parameters:
        R : float, radius of the disk

    Returns:
        r : numpy array [x, y, 0.0], the position vector of the point
    """
    theta = 2 * np.pi * np.random.rand()  # uniform angle in [0, 2π]
    r = R * np.sqrt(np.random.rand())  # sqrt ensures uniform density in disk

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
    """
    Compute time evaluation points for particle integration.

    Automatically determines appropriate time range and step size based on field
    parameters and particle initial conditions.

    Parameters:
        par : Particle_parameters, particle parameters including initial time
        fields_list : list of plane_wave_field objects
        t_max : str or float, maximum time ("auto" for automatic calculation)
        NT : str or int, number of time steps ("auto" for automatic calculation)

    Returns:
        t_max : float, computed maximum time
        t_eval : numpy array, time points for integration
    """
    field = fields_list[0]

    # Auto-determine maximum time based on field duration
    if t_max == "auto":
        t_max = (field.Nc + field.Nt) * field.T
    if NT == "auto":
        NT = 20
        d_tau = field.T / NT
    elif NT == 0:
        d_tau = t_max - par.t0
    else:
        d_tau = field.T / NT

    # Account for field delays
    t_max += max([field.delay / (2 * np.pi) * field.T for field in fields_list])
    N = int((t_max - par.t0) / d_tau)
    t_eval = np.linspace(par.t0, t_max, N + 1, endpoint=True)
    return t_max, t_eval


def lorentz_rhs(tau, y, fields_list: list[fields.plane_wave_field]):
    """
    Right-hand side of the Lorentz force equations for solve_ivp.

    Implements the full Lorentz force: F = q(E + v × B)
    in 4D relativistic form using the Faraday tensor F^μν.

    Parameters:
        tau : float, proper time (independent variable)
        y : numpy array, state vector [x0, x1, x2, x3, p0, p1, p2, p3]
             where x^μ are spacetime coordinates and p^μ are 4-momentum components
        fields_list : list of plane_wave_field objects

    Returns:
        numpy array : derivatives [dx/dτ, dp/dτ] for solve_ivp

    Physics:
        dx^μ/dτ = p^μ/m
        dp^μ/dτ = q F^μν p_ν / m
    """
    x = y[:4]  # spacetime coordinates
    u = y[4:]  # 4-velocity (p^μ/m)

    # Compute total Faraday tensor from all fields
    F = np.zeros((4, 4))
    for field in fields_list:
        F += field.F_exact(x)

    # Equations of motion
    dx_dtau = u  # dx^μ/dτ = p^μ/m
    du_dtau = au.e_0 * np.dot(F, u * metric)  # dp^μ/dτ = q F^μν p_ν / m

    return np.concatenate((dx_dtau, du_dtau))


def ponderomotive_rhs(tau, y, fields_list: list[fields.plane_wave_field]):
    """
    Right-hand side of the ponderomotive force equations for solve_ivp.

    Implements the ponderomotive force approximation: where the particle experiences an effective mass due to field dressing.

    Parameters:
        tau : float, proper time (independent variable)
        y : numpy array, state vector [x0, x1, x2, x3, p0, p1, p2, p3]
        fields_list : list of plane_wave_field objects

    Returns:
        numpy array : derivatives [dx/dτ, dp/dτ] for solve_ivp

    Physics:
        dx^μ/dτ = p^μ/M
        dp^μ/dτ = (c²∇M - p·∇M p)/M
        where M is the dressed mass: M = m√(1 + ⟨A²⟩/m²c²)
    """
    x = y[:4]  # spacetime coordinates
    u = y[4:]  # 4-velocity

    # Compute dressed mass and its gradient
    M = fields.dressed_mass(fields_list, x)  # effective mass
    d_mu_M = fields.gradient_dressed_mass(fields_list, x)  # ∇M

    # Equations of motion with ponderomotive force
    dx_dtau = u  # dx^μ/dτ = p^μ/M
    du_dtau = (au.c**2 * d_mu_M - u * np.sum(u * d_mu_M * metric)) / M  # ponderomotive force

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

    def integrate_particle(self, t_span, t_eval, fields_list: list[fields.plane_wave_field], rhs_type="lorentz"):
        """
        Solves the equations of motion for one particle.

        Parameters:
            t_span: tuple (t_start, t_end) for integration
            t_eval: array of time points for evaluation
            fields_list: list of field objects
            rhs_type: string, either "lorentz" or "ponderomotive"

        Returns:
            sol: scipy OdeResult with trajectory and momenta
        """

        if rhs_type == "lorentz":
            rhs_function = lambda tau, y: lorentz_rhs(tau, y, fields_list)
        elif rhs_type == "ponderomotive":
            rhs_function = lambda tau, y: ponderomotive_rhs(tau, y, fields_list)
        else:
            raise ValueError(f"Invalid rhs_type: {rhs_type}. Must be 'lorentz' or 'ponderomotive'")

        sol = solve_ivp(
            fun=rhs_function,
            t_span=t_span,
            y0=self.y,
            method="RK45",  #  'DOP853' for better accuracy
            rtol=1e-6,
            t_eval=t_eval,
            # atol=1e-6,
        )
        self.y = sol.y

    def run(self, fields_list: list[fields.plane_wave_field], t_max=None, t_eval=None, rhs_type="lorentz"):
        if t_max is None or t_eval is None:
            print("t_max or t_eval is not provided, using compute_t_eval")
            t_max, t_eval = compute_t_eval(self.parameters, fields_list)
        t_span = (self.tau0, t_max)
        self.integrate_particle(t_span, t_eval, fields_list, rhs_type)


def _simulate_single_particle(p, fields_list, t_max=None, t_eval=None, rhs_type="lorentz"):
    p.run(fields_list, t_max=t_max, t_eval=t_eval, rhs_type=rhs_type)
    return p


def simulate_ensemble_parallel(
    particles: list[Particle],
    fields_list: list[fields.plane_wave_field],
    t_max=None,
    t_eval=None,
    N_cores=None,
    rhs_type="lorentz",
):
    """
    Run simulation for all particles in parallel.
    """
    if N_cores is None:
        N_cores = cpu_count()
    print(f"Running in parallel using {N_cores} cores...")
    with Pool(processes=N_cores) as pool:
        partial_func = functools.partial(
            _simulate_single_particle, fields_list=fields_list, t_max=t_max, t_eval=t_eval, rhs_type=rhs_type
        )
        # imap_unordered gives results as they come in
        results = list(tqdm.tqdm(pool.imap(partial_func, particles), total=len(particles), desc="Simulating"))

    return results


def simulate_ensemble_serial(
    particles: list[Particle], fields_list: list[fields.plane_wave_field], t_max=None, t_eval=None, rhs_type="lorentz"
):
    """
    Run simulation for all particles (currently serial).
    """

    for p in tqdm.tqdm(particles, desc="Simulating ensemble progress"):
        p.run(fields_list, t_max=t_max, t_eval=t_eval, rhs_type=rhs_type)

    return particles


def plot_final_state(
    particles: list[Particle],
    coordinate: str = "p_x",
    scale: float = 1.0,
    marker_size: float = 2.0,
    marker_type: str = "o",
    x_label: str = "x",
    y_label: str = "z",
    data_folder_name: str = None,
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
    fig.savefig(f"{data_folder_name}/final_state_{coordinate}.png")


def plot_coordinate_evolution(
    particles: list[Particle],
    coordinate: str = "p_x",
    number_of_particles: int = 100,
    first_particle: int = 0,
    t_eval: np.array = None,
    scale=1.0,
    data_folder_name: str = None,
):
    """
    Plot the time evolution of a coordinate of the particles.

    Parameters:
        particles: list of Particle objects
        coordinate: coordinate to plot choices are (x, y, z, p_x, p_y, p_z)
        number_of_particles: number of particles to plot
        first_particle: index of the first particle to plot
        t_eval: time array (must be already in units of T)
        scale: scale factor for the coordinate (needed only for x, y, z, for p_x, p_y, p_z it is set as au.m_0 * au.c, for testing p dot p it is set as (au.m_0 * au.c**2)**2)
    """
    if coordinate in ["p_x", "p_y", "p_z"]:
        scale_string = " [mc]"
        scale = au.m_0 * au.c
        file_name = coordinate
    elif coordinate == "p^2":
        scale_string = " [mc^2]"
        scale = (au.m_0 * au.c) ** 2
        file_name = "p_dot_p"
    elif coordinate in ["x", "y", "z"]:
        scale_string = " [λ]"
        file_name = coordinate
    else:
        print(f"Invalid coordinate: {coordinate}; plotting p^2")
        coordinate = "p^2"
        scale_string = " [mc^2]"
        scale = (au.m_0 * au.c) ** 2

    fig, ax = plt.subplots()
    ax.set_xlabel(f"t [T]")
    ax.set_ylabel(f"${coordinate}$ {scale_string}")
    ax.set_title(f"time evolution of ${coordinate}$")
    if coordinate != "p^2":
        coordinate_index = list_of_coordinates[coordinate]
        for i in range(number_of_particles):
            ax.plot(t_eval, particles[first_particle + i].y[coordinate_index, :] / scale)
    else:
        for i in range(number_of_particles):
            ax.plot(
                t_eval,
                [
                    np.sum(metric * particles[first_particle + i].y[4:, j] * particles[first_particle + i].y[4:, j])
                    / scale
                    for j in range(len(t_eval))
                ],
            )
    plt.show()
    fig.savefig(f"{data_folder_name}/time_evolution_{file_name}.png")
