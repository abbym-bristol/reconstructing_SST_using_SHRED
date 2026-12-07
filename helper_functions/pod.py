"""pod.py

Partially adapted from qr_place in https://github.com/Jan-Williams/pyshred/blob/main/processdata.py
"""
import numpy as np
import scipy


def svd_basis(data_matrix, num_modes=None):
    """Compute POD basis, without QR

    Args:
        data_matrix (numpy array): training dataset of shape (N (number of training samples) x m (full-field size))
        num_modes (int, optional): number of POD modes to use, r

    Returns one of the following, depending on if num_modes is None:
        U (numpy array): POD basis, U, from training data, shape (m, >= num_modes)
        U_r (numpy array): POD basis of the first num_sensors POD modes
    """
    X_train = data_matrix.T  # invert to shape (m x N)
    U, S, Vt = np.linalg.svd(X_train, full_matrices=False)

    if num_modes is not None:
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
            optimised using QR decomposition
    """
    U_r = svd_basis(data_matrix, num_sensors)

    q, r, pivot = scipy.linalg.qr(U_r.T, pivoting=True)
    sensor_locs = pivot[:num_sensors]

    return sensor_locs
