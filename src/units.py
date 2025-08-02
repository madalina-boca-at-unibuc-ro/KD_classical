# src/units.py
import numpy as np


class Units:
    """Container for fundamental physical constants (SI units)."""

    def __init__(self):
        self.c = 137.036  # speed of light in vacuum (atomic units)
        self.h = 2 * np.pi  # Planck constant (atomic units)
        self.hbar = 1.0  # Reduced Planck constant (atomic units)
        self.e_0 = 1.0  # Elementary charge (atomic units)
        self.epsilon_0 = 1.0 / (4.0 * np.pi)  # Vacuum permittivity (atomic units)
        self.mu_0 = 1.0 / (
            self.c**2 * self.epsilon_0
        )  # Vacuum permeability (atomic units)
        self.m_0 = 1.0  # Electron mass (atomic units)

    def __str__(self):
        return "atomic units:\n\t" + "\n\t".join(
            f"{k} = {v}" for k, v in self.__dict__.items()
        )


au = Units()
