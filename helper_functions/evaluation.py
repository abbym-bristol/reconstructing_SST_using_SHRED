"""evaluation.py"""

import numpy as np

from helper_functions.area_weighting import area_weighted_mean

COLOURS = {"SHRED-LSTM":"#FC8200",
           "SHRED-GRU": "#03C831",
           "SDN": "#00649E",
           "POD": "#FEE500",
           "RBFI": "#68BEF1",
           "Truth": "#000000"
           }


def weighted_mae(y_true, y_pred, weights):
    """Weighted Mean Absolute Error given by:
    
    1/Σw_ij Σ|u_ij - û_ij|w_ij,

    where u is y_true, û is y_pred and w are the corresponding weights.

    Args:
        See evaluate_metrics

    Returns:
        (float): mean MAE value across all weeks in y_pred
    """
    err = y_true - y_pred
    mae_by_week = np.sum(np.abs(err) * weights, axis=1) / np.sum(weights)  # Sum over each week, not across all weeks
    return np.mean(mae_by_week)


def weighted_mse(y_true, y_pred, weights):
    """Weighted Mean Square Error given by:
    
    1/Σw_ij Σ(u_ij - û_ij)**2|w_ij,

    where u is y_true, û is y_pred and w are the corresponding weights.

    Args:
        See evaluate_metrics

    Returns:
        (float): mean MSE value across all weeks in y_pred
        mse_by_week (numpy array): MSE for each week in y_pred
    """
    err = y_true - y_pred
    mse_by_week = np.sum(err**2 * weights, axis=1) / np.sum(weights)  # Sum over each week, not across all weeks
    return np.mean(mse_by_week), mse_by_week


def weighted_r2(y_true, y_pred, weights):
    """Weighted R squared correlation given by:
    
    R2 = 1 - MSE/VAR
    VAR = 1/Σw_ij Σ(u_ij - ū_ij)**2|w_ij
    ū = (Σu_ij * w_ij)/Σw_ij

    where u is y_true, ū is the weighted mean of y_true and w are the corresponding weights.

    Args:
        See evaluate_metrics

    Returns:
        (float): mean R2 value across all weeks in y_pred
    """
    _, mse_by_week = weighted_mse(y_true, y_pred, weights)
    y_bar = np.sum(weights * y_true, axis=1) / np.sum(weights)
    var_by_week = np.sum((y_true - y_bar[:, None])**2 * weights, axis = 1) / np.sum(weights)
    r2_by_week = 1 - mse_by_week/var_by_week
    return np.mean(r2_by_week)  # mean at the end to treat every week equally


def evaluate_metrics(y_true, y_pred, weights, print_results=True):
    """Calculate metrics from test reconstructions

    Args:
        y_true (numpy array): corresponding true y (full-field) for each sequence (week) in test set
        y_pred (numpy array): predicted y (full-field) for each sequence (week) in test set
        weights (numpy array): area weights corresponding to the predicted full-field shape (y_pred.shape[1])
        print_results (bool): whether to print results out

    Returns:
        metrics (dict): dictionary of metrics results
    """
    # Check if all weights are 1
    label = "unweighted" if np.all(weights == 1) else "area-weighted"

    mse, _ = weighted_mse(y_true, y_pred, weights)
    metrics = {
        "MAE": weighted_mae(y_true, y_pred, weights),
        "MSE": mse,
        "R2": weighted_r2(y_true, y_pred, weights)
    }

    if print_results:
        print(f"Metrics ({label}):")
        for k,v in metrics.items():
            print(f"{k}:\t{v:.3f}")

    return metrics


def mask_array_by_lat_long(array, lats, longs, area="GS"):
    """Mask an array of data that corresponds to the latitude and longitude coordinates stored in lats and longs,
    to a specified area.

    Args:
        array (numpy array): array of data, of length equal to len(lats) and len(longs)
        lats (numpy array): array of latitudes corresponding to array values
        longs (numpy array): array of longitudes corresponding to array values
        area (str, optional): area to crop to. Current options are "NA" (which will filter to the NA basin), or
            "GS" (Gulf stream region of NA basin). Defaults to "GS".

    Returns:
        masked (numpy array): copy of array with data outside of lat & long masked as NaN.
    """  # noqa: D205
    if area == "GS":
        min_lat, max_lat = 30.0, 50.0
        min_long, max_long = -80.0, -30.0
    elif area == "NA":
        min_lat, max_lat = 0.0, 60.0
        min_long, max_long = -80.0, 0.0
    else:
        ValueError("Area specified is not currently configured.")

    valid_mask = (
        (lats >= min_lat) & (lats <= max_lat) &
        (longs >= min_long) & (longs <= max_long)
    )

    masked = array.copy()
    masked[:, ~valid_mask] = np.nan
    return masked


# ---------- evaluating_sst.py specific helpers ----------

def metric_weighting(arg_weighting, weights):
    """Configure weighting for metrics

    Optional to evaluate metrics using area-weighting. 
        - If desired, arg_weighted will be True
        - reconstructing_sst.py always calculates area weights regardless of if used in the loss function,
        these are passed in as weights

    Args:
        arg_weighting (bool): Whether to use area-weighting for metrics.
        weights (numpy array): Area weights corresponding to the full-field shape.
    
    Returns:
        metrics_weights (numpy array): metric weights either using area-weights or all ones.
    """
    if arg_weighting:
        # Case where we want to do area-weighted metrics
        metric_weights = weights
    else:
        # Case where we don't want to do area-weighted metrics
        metric_weights = np.ones(len(weights))

    return metric_weights


def mean_and_std_locations(test_recons_dict):
    """Get mean and standard deviation across a number of reconstructions at varying sensor locations
    
    Args:
        test_recons_dict (dict): 
            keys: model names, 
            values (dict): keys: locations {loc_i} and
                           values: reconstructions made by model for each item in test set
    
    Returns:
        mean_test_recons (dict): keys: model names, values: mean reconstruction SST, for each item in test set
        std_test_recons (dict):  keys: model names, values: std in reconstruction SST, for each item in test set
    """
    mean_test_recons = {}
    std_test_recons = {}
    for name, data in test_recons_dict.items():
        stacked = np.stack(list(data.values()), axis=0)
        mean_test_recons[name] = np.mean(stacked, axis=0)
        std_test_recons[name] = np.std(stacked, axis=0)
    return mean_test_recons, std_test_recons
