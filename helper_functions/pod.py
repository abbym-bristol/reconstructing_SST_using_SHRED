"""pod.py

Partially adapted from qr_place in https://github.com/Jan-Williams/pyshred/blob/main/processdata.py
"""
import numpy as np
import scipy

from helper_functions.reconstructions import pod_reconstructions


def svd_basis(data_matrix, num_modes=None):
    """Compute POD basis, without QR

    Args:
        data_matrix (numpy array): training dataset of shape (N (number of training samples) x m (full-field size))
        num_modes (int, optional): number of POD modes to use, r

    Returns:
        U_r (numpy array): POD basis of the first num_sensors POD modes
    """
    X_train = data_matrix.T  # invert to shape (m x N)
    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)

    if num_modes:
        U_r = U[:, :num_modes] # first num_modes POD modes
        return U_r  # return first num_modes of U
    else:
        return U  # return U, the POD basis from training data, shape (m)


def qr_place(data_matrix, num_sensors):
    """QR placement
    
    Takes a (N x m) data matrix consisting of N samples of an m dimensional state and 
    number of sensors, returns QR placed sensors and U_r for the SVD X = U S V^T.

    Note: QR placement with r (num_modes) = p (num_sensors) is an established method.

    Args:
        data_matrix (numpy array): training dataset
        num_sensors (int): number of sensors being used

    Returns:
        sensor_locs (numpy array): indexes of the sensor locations to use for the model,
            optimised using QR decomposition.
        U_r (numpy array): POD basis of the first num_sensors POD modes
    """
    U_r = svd_basis(data_matrix, num_sensors)

    q, r, pivot = scipy.linalg.qr(U_r.T, pivoting=True)
    sensor_locs = pivot[:num_sensors]

    return sensor_locs


def select_num_modes(val_windows, num_sensors, sensor_locations,
                     sensor_placement, U, candidate_rs=None):
    """Choose r (< p) by minimising reconstruction error on validation data.

    Args:
        val_windows (dict): validation windows from build_windows
        num_sensors (int): number of synthetic sensors, p
        pod_basis (numpy array): POD basis, U, from training data, shape (m, >= num_modes)
        sensor_locations (numpy array): sensor locations corresponding to indices in the full-field data
        sensor_placement (str): type of sensor placement to use; choices are random or QR
        candidate_rs (iterable, optional): values of r to try; defaults to 1, .., p-1

    Returns:
        best_r (int), errors (dict r -> relative L2 error)
    """
    if candidate_rs is None:
        candidate_rs = range(1, num_sensors)

    val_truth = val_windows["truth"]  # true normalised full fields for the validation windows, shape (N, m)

    errors = {}
    for r in candidate_rs:
        recons = pod_reconstructions(val_windows, r, num_sensors, sensor_locations,
                                     sensor_placement, U, cond_warn=np.inf)
        
        errors[r] = np.linalg.norm(recons - val_truth) / np.linalg.norm(val_truth)

    best_r = min(errors, key=errors.get)
    return best_r, errors
