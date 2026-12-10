"""windows.py
 
Decides how sensor inputs line up with full-field targets.
Every model (SHRED, SDN, POD, RBFI) takes a view of these arrays, so their
train/val/test samples are aligned by construction.
"""
import numpy as np


def get_window_indexes(data_split, dates, lags):
    """Configure windows of data of length lags weeks for a specified dataset (data_split)
    
    Args:
        data_split (numpy array): normalised data for one split (train, val or test set), 
            full-field with shape (T, m).
        dates (numpy array): dates for data, shape (T,).
        lags (int): sequence length in weeks.

    Returns: dict containing:
        end_idxs (numpy array): indexes at the end of each window of length lags (N,).
        end_dates (numpy array): date corresponding to the end of each window (N,),
            where N = T - lags + 1.
    """
    if len(data_split) != len(dates):
        raise ValueError("data and dates must have the same length")
    if len(data_split) < lags:
        raise ValueError(f"Split has {len(data_split)} weeks, fewer than lags={lags}")

    end_idxs = np.arange(lags - 1, len(data_split))

    return {
        "end_idxs": end_idxs,
        "end_dates": np.asarray(dates)[end_idxs]
    }


def build_sensor_windows(end_idxs, data_split, lags, sensor_locations, truth=None):
    """Window one data split (train, val or test set) into aligned sensor inputs and full-field ground truth
    
    Target time t (for every t from lags-1 to the final week, inclusive) has:
        sensor_seqs[i] = data[t-lags+1 : t+1, sensor_locations]  - sensor history ending at t (SHRED)
        sensor_now[i]  = data[t, sensor_locations]               - sensor values at t only (SDN, POD, RBFI)
        truth[i]       = data[t]                                  - full field at t
    
    Args:
        end_idxs (numpy array): indexes at the end of each window of length lags.
        data_split (numpy array): normalised data for one split (train, val or test set), 
            full-field with shape (T, m).
        lags (int): sequence length in weeks.
        sensor_locations (numpy array): sensor indices in the full field.
        truth (numpy array, optional): normalised ground truth to use (if already sliced).
    
    Returns:
        windows (dict): sensor_seqs (N, lags, n_sensors), sensor_now (N, n_sensors),
            truth (N, m), where N = T - lags + 1.
    """
    sensor_seqs = np.stack([data_split[t - lags + 1:t + 1, sensor_locations] for t in end_idxs])
    if truth is None:
        # If haven't already split truth outside this function, need to calculate it
        truth = data_split[end_idxs]

    windows = {
        "truth": truth,
        "sensor_seqs": sensor_seqs,
        "sensor_now": sensor_seqs[:, -1, :],
    }
    return windows


def build_windows(data, dates, sensor_locations, lags):
    """Window one data split into aligned sensor inputs and full-field targets
 
    Target time t (for every t from lags-1 to the final week, inclusive) has:
        sensor_seqs[i] = data[t-lags+1 : t+1, sensor_locations]  - sensor history ending at t (SHRED)
        sensor_now[i]  = data[t, sensor_locations]               - sensor values at t only (SDN, POD, RBFI)
        truth[i]       = data[t]                                  - full field at t
        dates[i]       = dates[t]
 
    Args:
        data (numpy array): normalised data for one split, full-field with shape (T, m).
        dates (numpy array): dates for data, shape (T,).
        sensor_locations (numpy array): sensor indices in the full field.
        lags (int): sequence length in weeks.
 
    Returns:
        windows (dict): sensor_seqs (N, lags, n_sensors), sensor_now (N, n_sensors),
            truth (N, m), dates (N,), target_idx (N,), where N = T - lags + 1.
    """
    window_idxs = get_window_indexes(data, dates, lags)
    sensor_seqs = np.stack([data[t - lags + 1:t + 1, sensor_locations] for t in window_idxs["end_idxs"]])
 
    return {
        "sensor_seqs": sensor_seqs,
        "sensor_now": sensor_seqs[:, -1, :],
        "truth": data[window_idxs["end_idxs"]],
        "dates": window_idxs["end_dates"],
        "target_idx": window_idxs["end_idxs"],
    }
 