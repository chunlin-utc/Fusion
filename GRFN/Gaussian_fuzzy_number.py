import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def gaussian_fuzzy_number(x, m, h):
    """
    Computes the membership function of a Gaussian fuzzy number (GFN).

    Parameters:
    - x: A scalar value representing a point.
    - m: The mode (mean) of the Gaussian fuzzy number.
    - h: The precision (greater value means narrower peak).

    Returns:
    - The value of the membership function at point x.
    """
    return np.exp(-0.5 * h * (x - m)**2)

def gaussian_fuzzy_vector(x, m, H):
    """
    Computes the membership function of a Gaussian fuzzy vector (GFV).

    Parameters:
    - x: A numpy array representing a point in the space.
    - m: The mode (mean) of the Gaussian fuzzy vector, a numpy array of the same dimensionality as x.
    - H: The precision matrix, which should be a square symmetric positive semi-definite matrix.

    Returns:
    - The value of the membership function at point x.
    """
    # Compute the membership function value
    diff = x - m
    return np.exp(-0.5 * np.dot(np.dot(diff.T, H), diff))

