"""Coordinate measurements shared by the augmentation audit and its tests."""
import numpy as np


def relative_iris(points):
    """Iris centre in the eye-corner basis, normalised by corner distance."""
    points = np.asarray(points, dtype=float)
    if points.shape != (3, 2):
        raise ValueError('Expected iris centre and two eye corners as three 2D points')
    iris, a, b = points
    axis = b-a
    distance = np.linalg.norm(axis)
    if distance < 1:
        return np.array([np.nan, np.nan])
    offset = iris - (a+b)/2
    return np.array([offset @ axis, offset @ np.array([-axis[1], axis[0]])]) / distance**2
