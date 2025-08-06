"""
Electromagnetic field module for particle dynamics simulations.

This module provides classes and functions for defining and computing electromagnetic
fields, particularly plane waves, and their effects on charged particles.

Key components:
- plane_wave_parameters: Base class for field parameters
- plane_wave_field: Electromagnetic plane wave implementation
- F_exact: Exact Faraday tensor calculation
- F_num: Numerical Faraday tensor using finite differences
- dressed_mass: Ponderomotive mass calculation
- gradient_dressed_mass: Gradient of ponderomotive mass

Physics:
- Plane wave fields: E = -∂A/∂t, B = ∇×A
- Faraday tensor: F^μν = ∂^μ A^ν - ∂^ν A^μ
- Ponderomotive force: F_p = -∇⟨A²⟩/(2m)
"""

import numpy as np
from pandas.core.base import ensure_wrapped_if_datetimelike
from units import au
import aux
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from aux import metric
from scipy.integrate import quad, quad_vec
from tqdm import tqdm


class plane_wave_parameters:
    """Parameters for a field."""

    def __init__(
        self,
        omega=0.057,
        tau=2.0,
        Nt=0,
        Nc=0,
        theta_n=0.0,
        phi_n=0.0,
        zeta_x=1.0 + 1.0j,
        zeta_y=0.0 + 0.0j,
        xi=0.1,
        delay=0.0,
    ):
        self.omega = omega
        self.tau = tau * 2 * np.pi
        self.T = 2 * np.pi / omega
        self.Nt = Nt if Nt > 0 else int(tau * 6)
        self.Nc = Nc
        self.wave_length = au.c * self.T
        self.theta_n = theta_n * np.pi
        self.phi_n = phi_n * np.pi
        self.n = np.concatenate(([1.0], aux.unit_vector_from_spherical(self.theta_n, self.phi_n)))
        self.k = self.omega / au.c * self.n
        r = aux.rotation_from_z_to_n(self.n[1:])
        t = np.sqrt(np.abs(zeta_x) ** 2 + np.abs(zeta_y) ** 2)
        self.zeta_x = zeta_x / t
        self.zeta_y = zeta_y / t
        epsilon = r.apply(np.array([self.zeta_x, self.zeta_y, 0.0]))
        self.epsilon = np.concatenate(([0.0], epsilon))
        self.xi = xi
        self.A_0 = self.xi * au.m_0 * au.c / au.e_0
        self.f_matrix_structure = np.outer(self.k, self.epsilon) - np.outer(self.epsilon, self.k)
        self.d_matrix_structure = np.outer(self.k, self.epsilon)
        # replace tau by tau**2
        self.tau = self.tau**2
        self.delay = delay * 2 * np.pi

    def __str__(self):
        return (
            f"plane wave field_parameters: \n\tomega={self.omega} \n\tT={self.T} \n\tlambda={self.wave_length} \n\ttau={self.tau} \n\tNt={self.Nt} \n\tNc={self.Nc}\n\tn=({self.n[0]:.3f}, {self.n[1]:.3f}, {self.n[2]:.3f}, {self.n[3]:.3f})\n\tepsilon=("
            + aux.format_complex_signed(self.epsilon[0], precision=3)
            + ", "
            + aux.format_complex_signed(self.epsilon[1], precision=3)
            + ", "
            + aux.format_complex_signed(self.epsilon[2], precision=3)
            + ", "
            + aux.format_complex_signed(self.epsilon[3], precision=3)
            + ")"
            + f"\n\txi={self.xi}"
            + f"\n\tdelay={self.delay/(2 * np.pi)} [T]"
        )


class plane_wave_field(plane_wave_parameters):
    """Field of a plane wave."""

    def __init__(
        self,
        xi=0.1,
        omega=0.057,
        tau=2.0,
        Nt=0,
        Nc=0,
        theta_n=0.0,
        phi_n=0.0,
        zeta_x=1.0 + 1.0j,
        zeta_y=0.0 + 0.0j,
        delay=0.0,
    ):
        super().__init__(
            omega=omega,
            tau=tau,
            Nt=Nt,
            Nc=Nc,
            theta_n=theta_n,
            phi_n=phi_n,
            zeta_x=zeta_x,
            zeta_y=zeta_y,
            xi=xi,
            delay=delay,
        )
        self.list_of_functions = {
            "env": self.env,
            "d_env": self.d_env_dphi,
            "A": self.A,
            "F_exact": self.F_exact,
            "F_num": self.F_num,
        }

    def __str__(self):
        return f"{super().__str__()}"

    def env(self, phi):
        """
        Compute the field envelope function.

        The envelope describes the temporal shape of the electromagnetic pulse:
        - Gaussian rise for t < 0
        - Constant amplitude for 0 ≤ t < 2πNc
        - Gaussian fall for t ≥ 2πNc

        Parameters:
            phi : float, phase variable (ωt - k·r)

        Returns:
            float : envelope value between 0 and 1
        """
        # Apply time delay
        phi = phi - self.delay

        # Gaussian rise (t < 0)
        if phi < 0:
            return np.exp(-(phi**2) / self.tau)
        # Constant amplitude (0 ≤ t < 2πNc)
        elif phi < 2 * np.pi * self.Nc:
            return 1.0
        # Gaussian fall (t ≥ 2πNc)
        else:
            return np.exp(-((phi - 2 * np.pi * self.Nc) ** 2) / self.tau)

    def d_env_dphi(self, phi):
        phi = phi - self.delay
        # Handle scalar input
        # tau is replaced by tau**2

        if phi < 0:
            return -2 * phi / self.tau * np.exp(-(phi**2) / self.tau)
        elif phi < 2 * np.pi * self.Nc:
            return 0.0
        else:
            phi_ret = phi - 2 * np.pi * self.Nc
            return -2 * phi_ret / self.tau * np.exp(-(phi_ret**2) / self.tau)

    def A(self, x):
        """
        Compute the 4-vector potential A^μ at spacetime point x.

        The vector potential is given by:
        A^μ = A₀ env(φ) Re(ε^μ exp(iφ))
        where φ = k·x is the phase and ε^μ is the polarization vector.

        Parameters:
            x : numpy array [t, x, y, z], 4-vector spacetime coordinates

        Returns:
            numpy array [A₀, A₁, A₂, A₃] : 4-vector potential components
        """
        # Compute phase: φ = k·x = ωt - k·r
        phi = np.dot(self.k, x * aux.metric)

        # Compute envelope and exponential factors
        env_val = self.env(phi)  # temporal envelope
        exp_val = np.exp(1.0j * phi)  # phase factor

        # Vector potential: A^μ = A₀ env(φ) Re(ε^μ exp(iφ))
        return self.A_0 * env_val * np.real(self.epsilon * exp_val)

    def d_A(self, x):
        """
        Computes the derivative partial^mu A^nu at point x.
        Parameters:
            x  : 4-vector (numpy array with shape (4,))

        Returns:
            d_A_dphi : 4x4 matrix (numpy array)
        """
        phi = np.dot(self.k, x * aux.metric)
        env_val = self.env(phi)
        d_env_val = self.d_env_dphi(phi)

        # Precompute the complex exponential once
        exp_val = np.exp(1.0j * phi)
        complex_factor = (d_env_val + 1.0j * env_val) * exp_val

        # Compute the antisymmetric tensor directly
        d_mu_A_nu = self.A_0 * np.real(complex_factor * self.d_matrix_structure)

        return d_mu_A_nu

    def F_exact(self, x):
        """
        Compute the exact Faraday tensor F^μν at spacetime point x.

        The Faraday tensor is computed using the exact analytical formula:
        F^μν = A₀ (∂φ env + i env) exp(iφ) (k^μ ε^ν - ε^μ k^ν)

        This gives the electromagnetic field components:
        E = -∂A/∂t, B = ∇×A

        Parameters:
            x : numpy array [t, x, y, z], 4-vector spacetime coordinates

        Returns:
            numpy array (4,4) : antisymmetric Faraday tensor F^μν
        """
        # Compute phase and field factors
        phi = np.dot(self.k, x * aux.metric)  # phase: φ = k·x
        env_val = self.env(phi)  # envelope
        d_env_val = self.d_env_dphi(phi)  # envelope derivative

        # Precompute complex factor for efficiency
        exp_val = np.exp(1.0j * phi)  # phase factor
        complex_factor = (d_env_val + 1.0j * env_val) * exp_val

        # Faraday tensor: F^μν = A₀ (∂φ env + i env) exp(iφ) (k^μ ε^ν - ε^μ k^ν)
        F = self.A_0 * np.real(complex_factor * self.f_matrix_structure)

        return F

    def F_num(self, x, dx=1e-4):
        """
        Computes the Faraday tensor F_{mu nu} at point x using central finite differences.

        Parameters:
            x  : 4-vector (numpy array with shape (4,))
            dx : spacing for finite differences

        Returns:
            F : 4x4 antisymmetric matrix (numpy array)
        """
        F = np.zeros((4, 4))

        # Loop over mu, nu
        for mu in range(4):
            # x + dx_mu
            x_fwd = x.copy()
            x_fwd[mu] += dx
            A_fwd = self.A(x_fwd)

            # x - dx_mu
            x_bwd = x.copy()
            x_bwd[mu] -= dx
            A_bwd = self.A(x_bwd)

            # ∂_mu A_nu ≈ (A_nu(x + dx_mu) - A_nu(x - dx_mu)) / (2*dx)
            dA_dmu = (A_fwd - A_bwd) / (2 * dx)

            for nu in range(4):
                F[mu, nu] = dA_dmu[nu] * metric[mu]

        # Anti-symmetrize: F^{mu nu} = ∂^mu A^nu - ∂^nu A^mu
        # use metric[mu] to compute the contravariant derivative
        F = F - F.T
        return F

    def plot_1D(self, function_name="A", index=(1,)):
        if function_name in ["env", "d_env"]:
            phi_min = -2 * np.pi * self.Nt
            phi_max = 2 * np.pi * (self.Nc + self.Nt) + self.delay
            phi = np.linspace(phi_min, phi_max, 20 * (2 * self.Nt + self.Nc + self.delay / (2 * np.pi)))
            plot_array = np.zeros(len(phi))
            for i, phi_val in enumerate(phi):
                plot_array[i] = self.list_of_functions[function_name](phi_val)
            plt.plot(phi, plot_array)
            plt.xlabel(r"$\phi$")
            plt.ylabel(function_name)
            plt.title(function_name)
            plt.grid(True)
            plt.show()
            return
        else:
            t_min = -self.Nt * self.T
            t_max = (self.Nc + self.Nt) * self.T
            t = np.linspace(t_min, t_max, 20 * (2 * self.Nt + self.Nc))
            plot_array = np.zeros(len(t))
            for i, t_val in enumerate(t):
                x_val = np.array([au.c * t_val, 0.0, 0.0, 0.0])
                plot_array[i] = self.list_of_functions[function_name](x_val)[*index]
            plt.plot(t / self.T, plot_array)
            plt.xlabel("Time / T")
            plt.ylabel(function_name + "[" + ", ".join(map(str, index)) + "]")
            plt.title(function_name + "[" + ", ".join(map(str, index)) + "]")
            plt.grid(True)
            plt.show()
            return


def plot_field_1D(field_list: list[plane_wave_field], function_name="A", index=(1,)):
    field = field_list[0]
    global_delay = max([field.delay for field in field_list])

    if function_name in ["env", "d_env"]:
        phi_min = -2 * np.pi * field.Nt
        phi_max = 2 * np.pi * (field.Nc + field.Nt) + global_delay
        phi = np.linspace(phi_min, phi_max, int(20 * (2 * field.Nt + field.Nc + global_delay / (2 * np.pi))))
        plot_array = np.zeros(len(phi))
        for i, phi_val in enumerate(phi):
            plot_array[i] = field.list_of_functions[function_name](phi_val)
        plt.plot(phi, plot_array)
        plt.xlabel(r"$\phi$")
        plt.ylabel(function_name)
        plt.title(function_name)
        plt.grid(True)
        plt.show()
        return
    else:
        t_min = -field.Nt * field.T
        t_max = (field.Nc + field.Nt + global_delay / (2 * np.pi)) * field.T
        t = np.linspace(t_min, t_max, int(20 * (2 * field.Nt + field.Nc + global_delay / (2 * np.pi))))
        plot_array = np.zeros(len(t))
        for i, t_val in enumerate(t):
            x_val = np.array([au.c * t_val, 0.0, 0.0, 0.0])
            plot_array[i] = field.list_of_functions[function_name](x_val)[*index]
            for field in field_list[1:]:
                plot_array[i] += field.list_of_functions[function_name](x_val)[*index]
        plt.plot(t / field.T, plot_array)
        plt.xlabel("Time / T")
        plt.ylabel(function_name + "[" + ", ".join(map(str, index)) + "]")
        plt.title(function_name + "[" + ", ".join(map(str, index)) + "]")
        plt.grid(True)
        plt.show()
        return


def animate_field_1D(field_list: list[plane_wave_field], function_name="A", index=(1,)):
    field_initial = field_list[0]
    global_delay = max([field_initial.delay for field in field_list])
    if function_name in ["env", "d_env"]:
        print("Not implemented")
        return

    z_max = (field_initial.Nc + field_initial.Nt + global_delay / (2 * np.pi)) * field_initial.wave_length
    z_min = -z_max
    z = np.linspace(z_min, z_max, int(20 * (2 * field_initial.Nt + field_initial.Nc + 2 * global_delay / (2 * np.pi))))
    plot_array = np.zeros(len(z))

    if function_name == "A":
        y_max = sum([field.A_0 for field in field_list]) * 1.2
    else:
        y_max = sum([field.A_0 * field.omega / au.c for field in field_list]) * 1.2

    fig, ax = plt.subplots()
    (line,) = ax.plot([], [], lw=2)
    ax.set_xlim(z[0] / field_initial.wave_length, z[-1] / field_initial.wave_length)
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel("z")
    ax.set_ylabel(function_name + "[" + ", ".join(map(str, index)) + "]")
    ax.set_title(function_name + "[" + ", ".join(map(str, index)) + "]")
    text = ax.text(0.95, 0.9, "", transform=ax.transAxes, ha="right")

    def init():
        line.set_data([], [])
        text.set_text("")
        return line, text

    def update(frame):
        t = z[frame] / au.c
        plot_array = np.zeros(len(z))
        for i, z_val in enumerate(z):
            x_val = np.array([au.c * t, 0.0, 0.0, z_val])
            plot_array[i] = field_initial.list_of_functions[function_name](x_val)[*index]
            for field in field_list[1:]:
                plot_array[i] += field.list_of_functions[function_name](x_val)[*index]
        line.set_data(z / field_initial.wave_length, plot_array)
        text.set_text(f"t = {t/field_initial.T:.2f} [T]")
        return line, text

    ani = FuncAnimation(fig, update, frames=len(plot_array), init_func=init, blit=True, interval=50)
    plt.show()
    return ani


def _A2(phi, field_list, x):
    A = np.zeros(4)
    for field in field_list:
        A += field.A(x + [phi, 0.0, 0.0, 0.0])
    return -np.sum(A * metric * A)


def _d_A_dot_A(phi, field_list, x):
    A = np.zeros(4)
    for field in field_list:
        A += field.A(x + [phi, 0.0, 0.0, 0.0])
    d_A = np.zeros((4, 4))
    for field in field_list:
        d_A += field.d_A(x + [phi, 0.0, 0.0, 0.0])
    return -np.dot(d_A, A * metric)


def averaged_A2(field_list: list[plane_wave_field], x: np.array):
    field_initial = field_list[0]
    wave_length = field_initial.wave_length

    res, error = quad(lambda phi: _A2(phi, field_list, x), -0.5 * wave_length, 0.5 * wave_length)
    res = res / wave_length * au.e_0**2 / (au.c**2 * au.m_0**2)
    return res


def dressed_mass(field_list: list[plane_wave_field], x: np.array):
    field_initial = field_list[0]
    wave_length = field_initial.wave_length

    res, error = quad(lambda phi: _A2(phi, field_list, x), -0.5 * wave_length, 0.5 * wave_length)
    res = res / wave_length * au.e_0**2 / (au.c**2 * au.m_0**2)
    res = au.m_0 * np.sqrt(1.0 + res)
    return res


def gradient_averaged_A2(field_list: list[plane_wave_field], x: np.array):
    field_initial = field_list[0]
    wave_length = field_initial.wave_length

    res, error = quad_vec(lambda phi: _d_A_dot_A(phi, field_list, x), -0.5 * wave_length, 0.5 * wave_length)
    res = 2.0 * res / wave_length * au.e_0**2 / (au.c**2 * au.m_0**2)
    return res


def gradient_dressed_mass(field_list: list[plane_wave_field], x: np.array):
    return gradient_averaged_A2(field_list, x) * au.m_0**2 / (2.0 * dressed_mass(field_list, x))


def plot_averaged_A2_heatmap(
    field_list, plane="yz", t=0.0, z=0.0, x=0.0, y=0.0, x_range=(-10, 10), y_range=(-10, 10), N=100, cmap="viridis"
):
    """
    Plot a heatmap of averaged_A2 in a selected 2D plane.

    Parameters:
        field_list : list of plane_wave_field objects
        plane      : str, one of "xy", "xz", "yz"
        t, x, y, z : fixed coordinates for the unused directions
        x_range    : tuple (min, max) for first axis in plane
        y_range    : tuple (min, max) for second axis in plane
        N          : grid resolution (NxN)
        cmap       : matplotlib colormap
    """
    initial_field = field_list[0]
    wave_length = initial_field.wave_length
    u = np.linspace(x_range[0], x_range[1], N)
    v = np.linspace(y_range[0], y_range[1], N)
    U, V = np.meshgrid(u, v)
    A2 = np.zeros_like(U)

    coord_map = {
        "xy": lambda u, v: np.array([t * wave_length, u * wave_length, v * wave_length, z * wave_length]),
        "xz": lambda u, v: np.array([t * wave_length, u * wave_length, y * wave_length, v * wave_length]),
        "yz": lambda u, v: np.array([t * wave_length, x * wave_length, u * wave_length, v * wave_length]),
    }

    if plane not in coord_map:
        raise ValueError(f"Invalid plane: {plane}. Choose from 'xy', 'xz', 'yz'.")

    coord_func = coord_map[plane]

    print(f"Computing averaged_A2 over the {plane.upper()} plane...")
    for i in tqdm(range(N), desc="Rows"):
        for j in range(N):
            x_vec = coord_func(U[i, j], V[i, j])
            A2[i, j] = averaged_A2(field_list, x_vec)

    plt.figure()
    plt.imshow(A2, origin="lower", extent=(*x_range, *y_range), aspect="auto", cmap=cmap)
    plt.colorbar(label=r"$\langle A^2 \rangle$")
    plt.xlabel(plane[0])
    plt.ylabel(plane[1])
    plt.title(rf"Averaged $A^2$ in {plane.upper()}-plane at fixed t={t}, z={z}")
    plt.grid(False)
    plt.tight_layout()
    plt.show()
