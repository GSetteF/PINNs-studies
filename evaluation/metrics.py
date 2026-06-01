import numpy as np


def compute_mae(u_pred, u_true):

    return np.mean(
        np.abs(u_pred - u_true)
    )


def compute_mse(u_pred, u_true):

    return np.mean(
        (u_pred - u_true)**2
    )


def compute_relative_l2(u_pred, u_true):

    numerator = np.linalg.norm(
        u_pred - u_true
    )

    denominator = np.linalg.norm(
        u_true
    )

    return numerator / denominator