"""evaluation.py"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helper_functions.area_weighting import (
    LatLongGrid,
    area_weighted_mean,
    area_weighted_std,
    infer_resolution,
)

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


# ---------- Plotting functions ----------

def plot_area_weighted_mean_SST(y_true, y_pred, area_weights, save_path, test_indices, colour_dict=COLOURS,
                               y_pred_std=None):
    """Area-weighted mean SST over time
    
    Args:
        y_true (numpy_array): ground truth data
        y_pred (dict): keys: model names, values: reconstructions made by model for each item in test set
        area_weights (numpy_array): area weights corresponding to the predicted full-field shape (y_pred.shape[1]) or None
        save_path (str): path to save figure under
        test_indices (dict): {"values": test indices to use, "label": x-axis label to use}
        colour_dict (dict, optional): keys: model names, values: colours specified in hexcode. Defaults to COLOURS.
        y_pred_std (dict, optional): keys: model names, values: standard deviations of area-weighted mean
            reconstructions over test indices. When provided, shades the mean +/- one standard deviation.

    Returns:
        None
    """
    truth_sst_mean = area_weighted_mean(data=y_true, area_weights=area_weights)
    sst_mean_dict = {
        test_indices["label"]: test_indices["values"],
        "Truth": truth_sst_mean
    }
    for name, data in y_pred.items():
        test_sst_mean = area_weighted_mean(data=data, area_weights=area_weights)
        sst_mean_dict[name] = test_sst_mean

    sst_mean_df = pd.DataFrame(sst_mean_dict)
    sst_mean_df = sst_mean_df.set_index(test_indices["label"])

    plt.figure()
    for name in y_pred.keys():  # For each model
        plt.plot(sst_mean_df[name], c=colour_dict[name], ls='-', label=name)
        if y_pred_std is not None:
            # spread = area_weighted_std(sigma=y_pred_std[name], area_weights=area_weights)  # If the errors are independent
            spread = area_weighted_mean(y_pred_std[name], area_weights)  
                # This is the upper bound of the spread if the cell errors are strongly/fully correlated
            plt.fill_between(
                sst_mean_df.index,
                sst_mean_df[name].to_numpy() - spread,
                sst_mean_df[name].to_numpy() + spread,
                color=colour_dict[name],
                alpha=0.3,
                label=f"{name} +/- 1 SD",
            )
    plt.plot(sst_mean_df["Truth"], c=colour_dict["Truth"], ls='--', label="Truth")
    plt.xticks(rotation=90)
    plt.xlabel(test_indices["label"])
    plt.ylabel("Area-weighted mean SST ($\\degree$C)")
    plt.legend(bbox_to_anchor=(1,1))
    plt.grid()
    plt.xlim(test_indices["values"][0], test_indices["values"][-1])
    plt.savefig(os.path.join(save_path, "area_weighted_mean_SST.png"), bbox_inches="tight", dpi=300)
    plt.close()


class AreaWeightedMeanErrorPlotter:
    """Calculate and plot latitude-integrated mean SST errors."""

    def __init__(self, y_true, y_pred, area_weights, save_path, test_indices, colour_dict=COLOURS, y_pred_std=None):
        """LatitudeIntegratedMeanErrorPlotter

        Args:
            area (str): area of ocean to use
            diff_dict (dict): keys: model names, values: difference between y_pred[model name] and y_true
            lats (numpy array): array of latitudes covered by diff_dict values
            save_path (str): path to save figure under
            colour_dict (dict, optional): keys: model names, values: colours specified in hexcode. Defaults to COLOURS.
            diff_std_dict (dict, optional): keys: model names, values: standard deviations of the errors at each
                test index and grid cell. Used to shade a conservative spread band. Defaults to None.
        """
        self.area_weights = area_weights
        self.save_path = save_path
        self.colour_dict = colour_dict
        self.test_indices = test_indices
        self.mean_errors = {}
        self.mean_error_stds = y_pred_std
        self.diff_dict = {}
    
        for name, data in y_pred.items():
            diff = data - y_true
            mean = area_weighted_mean(data=diff, area_weights=self.area_weights)
            self.diff_dict[name] = diff
            self.mean_errors[name] = np.array(mean)
    
        sst_diff_dict = {
            test_indices["label"]: test_indices["values"],
        }
        for name, data in self.mean_errors.items():
            sst_diff_dict[name] = data

        self.sst_diff_df = pd.DataFrame(sst_diff_dict).set_index(test_indices["label"])

    def get_diff_dict(self):
        """Return dictionary of differences (y_pred - y_true)"""
        return self.diff_dict

    def plot(self, individual=True, show_std=True):
        """Create individual model plots or one plot containing all models.

        Args:
            individual (bool, optional): wehther to plot individual (True) or one combined (False) plot
            show_std (bool, optional): whether to plot the standard deviation as a shaded area
    
        Returns:
            Plot(s) of area-weighted mean error
        """
        show_std = show_std and self.mean_error_stds is not None
        if individual:
            self._plot_individual_models(show_std)
        else:
            self._plot_all_models(show_std)

    def _plot_all_models(self, show_std=True):
        """Make combined plot of area-weighted mean error in SST over time

        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Combined plot of area-weighted mean error for all models in sst_diff_df.
        """
        plt.figure(figsize=(8,8))
        plt.hlines(0, self.test_indices["values"][0], self.test_indices["values"][-1], colors=['k'], linestyles=['-'], label="Truth")
        for name, data in self.sst_diff_df.items():
            plt.plot(data, c=self.colour_dict[name], label=name)
            if show_std:
                # spread = area_weighted_std(sigma=self.mean_error_stds[name], area_weights=self.area_weights)  # If the errors are independent
                spread = area_weighted_mean(self.mean_error_stds[name], self.area_weights)  
                # This is the upper bound of the spread if the cell errors are strongly/fully correlated
                plt.fill_between(
                    self.sst_diff_df.index,
                    self.sst_diff_df[name].to_numpy() - spread,
                    self.sst_diff_df[name].to_numpy() + spread,
                    color=self.colour_dict[name],
                    alpha=0.3,
                    label=f"{name} ±1 std dev",
                )
        plt.xticks(rotation=90)
        plt.xlim(self.test_indices["values"][0], self.test_indices["values"][-1])
        plt.ylabel("Area-weighted mean error ($\\degree$C)")
        plt.xlabel(self.test_indices["label"])
        plt.grid()
        plt.legend(bbox_to_anchor=(1,1))
        plt.savefig(os.path.join(self.save_path, "area_weighted_mean_error_all_models.png"), bbox_inches="tight", dpi=300)
        plt.close()

    def _plot_individual_models(self, show_std=True):
        """Make individual plots of area-weighted mean error in SST over time

        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Individual plots of area-weighted mean error for all models in sst_diff_df.
        """
        plt.figure(figsize=(8,8))
        for name, data in self.sst_diff_df.items():
            plt.plot(data, c=self.colour_dict[name], label="mean_error")
            plt.hlines(0, self.test_indices["values"][0], self.test_indices["values"][-1], colors=['k'], linestyles=['--'], label="Truth")
            if show_std:
                # spread = area_weighted_std(sigma=self.mean_error_stds[name], area_weights=self.area_weights)  # If the errors are independent
                spread = area_weighted_mean(self.mean_error_stds[name], self.area_weights)  
                    # This is the upper bound of the spread if the cell errors are strongly/fully correlated
                plt.fill_between(
                    self.sst_diff_df.index,
                    self.sst_diff_df[name].to_numpy() - spread,
                    self.sst_diff_df[name].to_numpy() + spread,
                    color=self.colour_dict[name],
                    alpha=0.3,
                    label="±1 std dev",
                )
            plt.xticks(rotation=90)
            plt.xlim(self.test_indices["values"][0], self.test_indices["values"][-1])
            plt.ylabel("Area-weighted mean error ($\\degree$C)")
            plt.xlabel(self.test_indices["label"])
            plt.grid()
            plt.legend()
            plt.savefig(os.path.join(self.save_path, f"area_weighted_mean_error_{name}.png"), bbox_inches="tight", dpi=300)
            plt.close()


class LatitudeIntegratedMeanErrorPlotter:
    """Calculate and plot latitude-integrated mean SST errors."""

    def __init__(self, area, diff_dict, lats, save_path, colour_dict=COLOURS, diff_std_dict=None):
        """LatitudeIntegratedMeanErrorPlotter

        Args:
            area (str): area of ocean to use
            diff_dict (dict): keys: model names, values: difference between y_pred[model name] and y_true
            lats (numpy array): array of latitudes covered by diff_dict values
            save_path (str): path to save figure under
            colour_dict (dict, optional): keys: model names, values: colours specified in hexcode. Defaults to COLOURS.
            diff_std_dict (dict, optional): keys: model names, values: standard deviations of the errors at each
                test index and grid cell. Used to shade a conservative spread band. Defaults to None.
        """
        self.area = area
        self.lats = lats
        self.save_path = save_path
        self.colour_dict = colour_dict
        self.latitude_values = np.unique(lats)
        self.mean_errors = {}
        self.mean_error_stds = None if diff_std_dict is None else {}

        for name, data in diff_dict.items():
            latitude_avg_diffs = np.array([
                pd.Series(diff_at_time).groupby(lats).mean().reindex(self.latitude_values).to_numpy()
                for diff_at_time in data
            ])
            self.mean_errors[name] = np.mean(latitude_avg_diffs, axis=0)

            if diff_std_dict is not None:
                # This is a conservative estimate, not a per-point standard deviation.
                latitude_avg_stds = np.array([
                    pd.Series(std_at_time).groupby(lats).mean().reindex(self.latitude_values).to_numpy()
                    for std_at_time in diff_std_dict[name]
                ])
                self.mean_error_stds[name] = np.mean(latitude_avg_stds, axis=0)

    def plot(self, individual=True, show_std=True):
        """Create individual model plots or one plot containing all models.

        Args:
            individual (bool, optional): wehther to plot individual (True) or one combined (False) plot
            show_std (bool, optional): whether to plot the standard deviation as a shaded area
    
        Returns:
            Plot(s) of latitude integrated mean error
        """
        show_std = show_std and self.mean_error_stds is not None
        if individual:
            self._plot_individual_models(show_std)
        else:
            self._plot_all_models(show_std)

    def _plot_all_models(self, show_std):
        """Make combined plot

        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Combined plot of latitude-integrated mean error for all models in avg_all_time_lat_avg_diffs.
        """
        plt.figure(figsize=(8, 8))
        plt.vlines(0, -90, 90, colors=['k'])

        for name, values in self.mean_errors.items():
            plt.plot(values, self.latitude_values, c=self.colour_dict[name], label=name)
            if show_std:
                spread = self.mean_error_stds[name]
                plt.fill_betweenx(
                    self.latitude_values,
                    values - spread,
                    values + spread,
                    color=self.colour_dict[name],
                    alpha=0.3,
                    label=f"{name} ±1 std dev",
                )

        if self.area == "world":
            plt.ylim(-90, 90)
        elif self.area == "NA":
            plt.ylim(0, 60)

        plt.xlabel('Latitude-integrated mean error ($\\degree$C)')
        plt.ylabel('Latitude')
        plt.grid()
        plt.legend(bbox_to_anchor=(1, 1), title="Model")
        plt.savefig(
            os.path.join(self.save_path, "lat_int_mean_error_all_models.png"),
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()

    def _plot_individual_models(self, show_std):
        """Make individual plots
        
        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Plots saved for each model in avg_all_time_lat_avg_diffs.
        """
        min_error = 0
        max_error = 0
        if show_std:
            for name, values in self.mean_errors.items():
                spread = self.mean_error_stds[name]
                max_error = max(max(values + spread), max_error)
                min_error = min(min(values - spread), min_error)
        else:
            for values in self.mean_errors.values():
                max_error = max(max(values), max_error)
                min_error = min(min(values), min_error)

        for name, values in self.mean_errors.items():
            plt.figure(figsize=(8, 8))
            plt.vlines(0, min(self.lats), max(self.lats), colors=['k'], linestyles=['--'])
            plt.plot(values, self.latitude_values, c=self.colour_dict[name], label="mean error")
            if show_std:
                spread = self.mean_error_stds[name]
                plt.fill_betweenx(
                    self.latitude_values,
                    values - spread,
                    values + spread,
                    color=self.colour_dict[name],
                    alpha=0.2,
                    label="±1 std dev",
                )

            if self.area == "world":
                plt.ylim(-90, 90)
            elif self.area == "NA":
                plt.ylim(0, 60)
            plt.xlim(min_error, max_error)
            plt.xlabel('Latitude-integrated mean error ($\\degree$C)')
            plt.ylabel('Latitude')
            plt.grid()
            plt.legend()
            plt.savefig(
                os.path.join(self.save_path, f"lat_int_mean_error_{name}.png"),
                bbox_inches="tight",
                dpi=300,
            )
            plt.close()
    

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
