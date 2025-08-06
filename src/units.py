"""
Physical constants and units for particle dynamics simulations.

This module defines fundamental physical constants in atomic units (a.u.),
which are convenient for atomic and particle physics calculations.

Atomic units are defined by setting:
- ℏ = 1 (reduced Planck constant)
- e = 1 (elementary charge)
- m_e = 1 (electron mass)
- 4πε₀ = 1 (vacuum permittivity)

This gives c = 137.036 (speed of light) and energy unit = 27.2 eV.
"""

import numpy as np


class Units:
    """
    Container for fundamental physical constants in atomic units.

    Atomic units are defined by setting ℏ = e = m_e = 4πε₀ = 1,
    which gives natural units for length (Bohr radius), time, and energy.
    """

    def __init__(self):
        # Speed of light in vacuum (atomic units)
        # In SI: c = 2.998×10⁸ m/s
        # In a.u.: c = 1/α ≈ 137.036 where α is the fine structure constant
        self.c = 137.036

        # Planck constant (atomic units)
        # In SI: h = 6.626×10⁻³⁴ J·s
        # In a.u.: h = 2π (since ℏ = 1)
        self.h = 2 * np.pi

        # Reduced Planck constant (atomic units)
        # In SI: ℏ = 1.055×10⁻³⁴ J·s
        # In a.u.: ℏ = 1 (by definition)
        self.hbar = 1.0

        # Elementary charge (atomic units)
        # In SI: e = 1.602×10⁻¹⁹ C
        # In a.u.: e = 1 (by definition)
        self.e_0 = 1.0

        # Vacuum permittivity (atomic units)
        # In SI: ε₀ = 8.854×10⁻¹² F/m
        # In a.u.: 4πε₀ = 1 (by definition)
        self.epsilon_0 = 1.0 / (4.0 * np.pi)

        # Vacuum permeability (atomic units)
        # In SI: μ₀ = 4π×10⁻⁷ H/m
        # In a.u.: μ₀ = 1/(c²ε₀) = 4π/c²
        self.mu_0 = 1.0 / (self.c**2 * self.epsilon_0)

        # Electron mass (atomic units)
        # In SI: m_e = 9.109×10⁻³¹ kg
        # In a.u.: m_e = 1 (by definition)
        self.m_0 = 1.0

    def __str__(self):
        return "atomic units:\n\t" + "\n\t".join(f"{k} = {v}" for k, v in self.__dict__.items())


au = Units()
