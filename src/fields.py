import numpy as np
from units import au
import aux


class plane_wave_parameters:
    """Parameters for a field."""

    def __init__(self, omega=0.057, tau=2.0, Nt=0, Nc=0, theta_n=0.0, phi_n=0.0):
        self.omega = omega
        self.tau = tau
        self.T = 2 * np.pi / omega
        self.Nt = Nt if Nt > 0 else int(tau * 5)
        self.Nc = Nc
        self.wave_length = au.c * self.T
        self.theta_n = theta_n * np.pi
        self.phi_n = phi_n * np.pi
        self.n = aux.unit_vector_from_spherical(theta_n, phi_n)

    def __str__(self):
        return f"field_parameters: \n\tomega={self.omega} \n\tT={self.T} \n\tlambda={self.wave_length} \n\ttau={self.tau} \n\tNt={self.Nt} \n\tNc={self.Nc}"
