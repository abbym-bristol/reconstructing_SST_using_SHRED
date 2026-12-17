"""area_weighted_sst_plotters.py"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from helper_functions.area_weighting import area_weighted_mean
from helper_functions.evaluation import COLOURS


class AreaWeightedMeanSSTPlotter:
    """Plot area-weighted mean SST"""

    def __init__(self, y_true, y_pred, area_weights, save_path, test_indices, colour_dict=COLOURS, y_pred_std=None):
        """AreaWeightedMeanSSTPlotter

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
        self.truth_sst_mean = area_weighted_mean(data=y_true, area_weights=self.area_weights)
        self.stds = y_pred_std
        self.models = y_pred.keys()

        self._calculate_mean_sst(y_pred)

    def _calculate_mean_sst(self, y_pred):
        """Calulcate area-weighted mean SST for each week in test set"""
        sst_mean_dict = {
            self.test_indices["label"]: self.test_indices["values"],
            "Truth": self.truth_sst_mean
        }
        for name, data in y_pred.items():
            sst_mean_dict[name] = area_weighted_mean(data=data, area_weights=self.area_weights)
    
        self.sst_mean_df = pd.DataFrame(sst_mean_dict)
        self.sst_mean_df = self.sst_mean_df.set_index(self.test_indices["label"])

    def plot(self, individual=True, show_std=True):
        """Create individual model plots or one plot containing all models.

        Args:
            individual (bool, optional): wehther to plot individual (True) or one combined (False) plot
            show_std (bool, optional): whether to plot the standard deviation as a shaded area
    
        Returns:
            Plot(s) of area-weighted mean error
        """
        show_std = show_std and self.stds is not None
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
        plt.plot(self.sst_mean_df["Truth"], c=self.colour_dict["Truth"], ls='--', label="Truth")
        for name in self.models:  # For each model
            plt.plot(self.sst_mean_df[name], c=self.colour_dict[name], ls='-', label=name)
            if show_std:
                # spread = area_weighted_std(sigma=y_pred_std[name], area_weights=area_weights)  # If the errors are independent
                spread = area_weighted_mean(self.stds[name], self.area_weights)  
                    # This is the upper bound of the spread if the cell errors are strongly/fully correlated
                plt.fill_between(
                    self.sst_mean_df.index,
                    self.sst_mean_df[name].to_numpy() - spread,
                    self.sst_mean_df[name].to_numpy() + spread,
                    color=self.colour_dict[name],
                    alpha=0.3,
                    label=f"{name} +/- 1 SD",
                )
        plt.xticks(rotation=90)
        plt.xlabel(self.test_indices["label"])
        plt.ylabel("Area-weighted mean SST ($\\degree$C)")
        plt.legend(bbox_to_anchor=(1,1))
        plt.grid()
        plt.xlim(self.test_indices["values"][0], self.test_indices["values"][-1])
        plt.savefig(os.path.join(self.save_path, "area_weighted_mean_SST_all_models.png"), bbox_inches="tight", dpi=300)
        plt.close()

       
    def _plot_individual_models(self, show_std=True):
        """Make individual plots of area-weighted mean error in SST over time

        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Individual plots of area-weighted mean error for all models in sst_diff_df.
        """
        for name in self.models:  # For each model
            plt.figure(figsize=(8,8))
            plt.plot(self.sst_mean_df["Truth"], c=self.colour_dict["Truth"], ls='--', label="Truth")
            plt.plot(self.sst_mean_df[name], c=self.colour_dict[name], ls='-', label="mean SST")
            if show_std:
                # spread = area_weighted_std(sigma=y_pred_std[name], area_weights=area_weights)  # If the errors are independent
                spread = area_weighted_mean(self.stds[name], self.area_weights)  
                    # This is the upper bound of the spread if the cell errors are strongly/fully correlated
                plt.fill_between(
                    self.sst_mean_df.index,
                    self.sst_mean_df[name].to_numpy() - spread,
                    self.sst_mean_df[name].to_numpy() + spread,
                    color=self.colour_dict[name],
                    alpha=0.3,
                    label="±1 std dev",
                )
            plt.xticks(rotation=90)
            plt.xlabel(self.test_indices["label"])
            plt.ylabel("Area-weighted mean SST ($\\degree$C)")
            plt.legend(bbox_to_anchor=(1,1))
            plt.grid()
            plt.xlim(self.test_indices["values"][0], self.test_indices["values"][-1])
            plt.savefig(os.path.join(self.save_path, f"area_weighted_mean_SST_{name}.png"), bbox_inches="tight", dpi=300)
            plt.close()


class AreaWeightedMeanErrorPlotter:
    """Calculate and plot area-weighted mean SST errors."""

    def __init__(self, y_true, y_pred, area_weights, save_path, test_indices, colour_dict=COLOURS, y_pred_std=None):
        """AreaWeightedMeanErrorPlotter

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
        self.mean_error_stds = y_pred_std

        self._calculate_mean_errors(y_pred, y_true)

    def _calculate_mean_errors(self, y_pred, y_true):
        """Calculate differences and make dataframe of these across the test set"""
        mean_errors = {}
        self.diff_dict = {}

        for name, data in y_pred.items():
            diff = data - y_true
            mean = area_weighted_mean(data=diff, area_weights=self.area_weights)
            self.diff_dict[name] = diff
            mean_errors[name] = np.array(mean)
    
        sst_diff_dict = {
            self.test_indices["label"]: self.test_indices["values"],
        }
        for name, data in mean_errors.items():
            sst_diff_dict[name] = data

        self.sst_diff_df = pd.DataFrame(sst_diff_dict).set_index(self.test_indices["label"])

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
        plt.hlines(0, self.test_indices["values"][0], self.test_indices["values"][-1], colors=['k'], linestyles=['-'])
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
        plt.legend(bbox_to_anchor=(1,1), title="Model")
        plt.savefig(os.path.join(self.save_path, "area_weighted_mean_error_all_models.png"), bbox_inches="tight", dpi=300)
        plt.close()

    def _plot_individual_models(self, show_std=True):
        """Make individual plots of area-weighted mean error in SST over time

        Args:
            show_std (bool, optional): whether to plot the standard deviation as a shaded area

        Returns:
            Individual plots of area-weighted mean error for all models in sst_diff_df.
        """
        for name, data in self.sst_diff_df.items():
            plt.figure(figsize=(8,8))
            plt.plot(data, c=self.colour_dict[name], label="mean error")
            plt.hlines(0, self.test_indices["values"][0], self.test_indices["values"][-1], colors=['k'], linestyles=['--'])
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

        self._calculate_mean_errors_and_stds(diff_dict, diff_std_dict)

    def _calculate_mean_errors_and_stds(self, diff_dict, diff_std_dict):
        """Mean error and standard deviations into dictionaries to plot"""
        self.mean_errors = {}
        self.mean_error_stds = None if diff_std_dict is None else {}

        for name, data in diff_dict.items():
            latitude_avg_diffs = np.array([
                pd.Series(diff_at_time).groupby(self.lats).mean().reindex(self.latitude_values).to_numpy()
                for diff_at_time in data
            ])
            self.mean_errors[name] = np.mean(latitude_avg_diffs, axis=0)

            if diff_std_dict is not None:
                # This is a conservative estimate, not a per-point standard deviation.
                latitude_avg_stds = np.array([
                    pd.Series(std_at_time).groupby(self.lats).mean().reindex(self.latitude_values).to_numpy()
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
