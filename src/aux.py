import numpy as np


def unit_vector_from_spherical(theta, phi):
    """
    Returns a unit vector in 3D space given spherical angles.
    theta: polar angle (from z-axis), in radians
    phi: azimuthal angle (from x-axis), in radians
    """
    return np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
