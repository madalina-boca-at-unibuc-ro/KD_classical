"""
Utility functions for particle dynamics simulations.

This module provides helper functions for coordinate transformations, rotations,
and physical calculations used throughout the simulation.

Key components:
- four_dot: 4D dot product with metric tensor
- unit_vector_from_spherical: Convert spherical to Cartesian coordinates
- rotation_from_z_to_n: Create rotation from z-axis to arbitrary direction
- format_complex_signed: Format complex numbers with signed imaginary part
- list_of_coordinates: Mapping of coordinate names to indices

Physics:
- Metric tensor: g^μν = diag(+1, -1, -1, -1) for Minkowski spacetime
- 4D dot product: a·b = g^μν a_μ b_ν
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Minkowski metric tensor: g^μν = diag(+1, -1, -1, -1)
metric = np.array([+1, -1, -1, -1], dtype=float)


def four_dot(a, b):
    """
    Compute the 4D dot product of two 4-vectors using the Minkowski metric.

    The 4D dot product is defined as: a·b = g^μν a_μ b_ν
    where g^μν = diag(+1, -1, -1, -1) is the Minkowski metric.

    Parameters:
        a : numpy array, first 4-vector [a₀, a₁, a₂, a₃]
        b : numpy array, second 4-vector [b₀, b₁, b₂, b₃]

    Returns:
        float : 4D dot product a·b = a₀b₀ - a₁b₁ - a₂b₂ - a₃b₃
    """
    return np.sum(a * b * metric)


def unit_vector_from_spherical(theta, phi):
    """
    Convert spherical coordinates to Cartesian unit vector.

    Converts spherical angles (θ, φ) to a unit vector in Cartesian coordinates:
    n = [sin(θ)cos(φ), sin(θ)sin(φ), cos(θ)]

    Parameters:
        theta : float, polar angle from z-axis (0 ≤ θ ≤ π), in radians
        phi : float, azimuthal angle from x-axis (0 ≤ φ < 2π), in radians

    Returns:
        numpy array [x, y, z] : unit vector in Cartesian coordinates

    Note:
        - θ = 0 gives direction along +z axis
        - θ = π/2, φ = 0 gives direction along +x axis
        - θ = π/2, φ = π/2 gives direction along +y axis
    """
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def format_complex_signed(z, precision=2):
    """
    Format complex numbers with signed imaginary part.

    Parameters:
        z : complex number
        precision : int, number of decimal places to display
    """
    sign = "+" if z.imag >= 0 else "-"
    return f"{z.real:.{precision}f} {sign} {abs(z.imag):.{precision}f}j"


def rotation_from_z_to_n(n):
    """
    Returns a scipy Rotation object that rotates the z-axis onto vector n.
    n must be a 3D unit vector.
    """
    z = np.array([0, 0, 1], dtype=float)
    if np.linalg.norm(n) != 1.0:
        raise ValueError("n must be a unit vector")

    if np.allclose(n, z):
        return Rot.identity()  # no rotation needed
    elif np.allclose(n, -z):
        # pi rotation around any axis perpendicular to z (e.g., x-axis)
        return Rot.from_rotvec(np.pi * np.array([1, 0, 0]))

    axis = np.cross(z, n)
    angle = np.arccos(np.clip(np.dot(z, n), -1.0, 1.0))
    return Rot.from_rotvec(angle * axis / np.linalg.norm(axis))


list_of_coordinates = {
    "t": 0,
    "x": 1,
    "y": 2,
    "z": 3,
    "E": 4,
    "p_x": 5,
    "p_y": 6,
    "p_z": 7,
}
