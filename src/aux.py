import numpy as np
from scipy.spatial.transform import Rotation as Rot

metric = np.array([+1, -1, -1, -1], dtype=float)


def four_dot(a, b):
    return np.sum(a * b * metric)


def unit_vector_from_spherical(theta, phi):
    """
    Returns a unit vector in 3D space given spherical angles.
    theta: polar angle (from z-axis), in radians
    phi: azimuthal angle (from x-axis), in radians
    """
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def format_complex_signed(z, precision=2):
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
