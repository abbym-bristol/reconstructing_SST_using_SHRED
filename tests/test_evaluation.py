"""Tests for the evaluation.py functions.
 
Run with: python -m pytest tests/

"""
import numpy as np

from helper_functions.evaluation import (
    mean_and_std_locations,
)
from helper_functions.evaluation_plotters import (
    AreaWeightedMeanErrorPlotter,
    AreaWeightedMeanSSTPlotter,
    LatitudeIntegratedMeanErrorPlotter,
)


def test_mean_and_std():
    """Check that mean_and_std_locations works as expected"""
    test_dict = {
            "model1": {
                "A": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),   # shape (2, 3)
                "B": np.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]),  # same shape as A
            },
            "model2": {
                "A": np.array([[1.0, 3.0, 3.0], [4.0, 3.0, 6.0]]),   # shape (2, 3)
                "B": np.array([[3.0, 8.0, 9.0], [13.0, 11.0, 12.0]]),  # same shape as A
            }
        }
    mean, std = mean_and_std_locations(test_dict)

    np.testing.assert_array_equal(mean["model1"], np.array([[4., 5., 6.], [7., 8., 9.]]))
    np.testing.assert_array_equal(mean["model2"], np.array([[2., 5.5, 6.], [8.5, 7., 9.]]))

    np.testing.assert_array_equal(std["model1"], np.array([[3., 3., 3.], [3., 3., 3.]]))
    np.testing.assert_array_equal(std["model2"], np.array([[1., 2.5, 3.], [4.5, 4., 3.]]))


def test_latitude_integrated_plotter_calculates_and_saves_plots(tmp_path):
    """The plotter averages by latitude and supports both output layouts."""
    lats = np.array([0, 0, 10, 10])
    differences = {
        "model1": np.array([[1, 3, 5, 7], [3, 5, 7, 9]]),
        "model2": np.array([[0, 2, 4, 6], [2, 4, 6, 8]]),
    }
    difference_stds = {
        name: np.full_like(data, 2)
        for name, data in differences.items()
    }
    colour_dict = {
        "model1": "#FC8200",
        "model2": "#03C831"
    }
    plotter = LatitudeIntegratedMeanErrorPlotter(
        area="NA",
        diff_dict=differences,
        lats=lats,
        save_path=tmp_path,
        diff_std_dict=difference_stds,
        colour_dict=colour_dict
    )

    np.testing.assert_array_equal(plotter.mean_errors["model1"], [3, 7])
    np.testing.assert_array_equal(plotter.mean_error_stds["model1"], [2, 2])

    plotter.plot(individual=False)
    plotter.plot(individual=True)

    assert (tmp_path / "lat_int_mean_error_all_models.png").is_file()
    assert (tmp_path / "lat_int_mean_error_model1.png").is_file()
    assert (tmp_path / "lat_int_mean_error_model2.png").is_file()


def test_area_weighted_mean_sst_plotter_calculates_and_saves_plots(tmp_path):
    """The SST plotter calculates area-weighted series and saves both layouts."""
    y_true = np.array([[1, 5], [3, 7]])
    y_pred = {
        "model1": np.array([[2, 9], [5, 11]]),
        "model2": np.array([[0, 3], [2, 5]]),
    }
    y_pred_std = {
        "model1": np.array([[1, 3], [2, 4]]),
        "model2": np.array([[2, 2], [4, 2]]),
    }
    area_weights = np.array([3, 1])
    test_indices = {"label": "Week", "values": np.array([10, 20])}
    colour_dict = {
        "Truth": "#000000",
        "model1": "#FC8200",
        "model2": "#03C831",
    }
    plotter = AreaWeightedMeanSSTPlotter(
        y_true=y_true,
        y_pred=y_pred,
        area_weights=area_weights,
        save_path=tmp_path,
        test_indices=test_indices,
        colour_dict=colour_dict,
        y_pred_std=y_pred_std,
    )

    np.testing.assert_allclose(plotter.truth_sst_mean, [2, 4])
    np.testing.assert_allclose(plotter.sst_mean_df["model1"], [3.75, 6.5])
    np.testing.assert_allclose(plotter.sst_mean_df["model2"], [0.75, 2.75])

    plotter.plot(individual=False, show_std=True)
    plotter.plot(individual=True, show_std=True)

    assert (tmp_path / "area_weighted_mean_SST_all_models.png").is_file()
    assert (tmp_path / "area_weighted_mean_SST_model1.png").is_file()
    assert (tmp_path / "area_weighted_mean_SST_model2.png").is_file()


def test_area_weighted_mean_error_plotter_calculates_and_saves_plots(tmp_path):
    """The error plotter calculates differences and saves both layouts."""
    y_true = np.array([[1, 5], [3, 7]])
    y_pred = {
        "model1": np.array([[2, 9], [5, 11]]),
        "model2": np.array([[0, 3], [2, 5]]),
    }
    y_pred_std = {
        "model1": np.array([[1, 3], [2, 4]]),
        "model2": np.array([[2, 2], [4, 2]]),
    }
    area_weights = np.array([3, 1])
    test_indices = {"label": "Week", "values": np.array([10, 20])}
    colour_dict = {
        "model1": "#FC8200",
        "model2": "#03C831",
    }
    plotter = AreaWeightedMeanErrorPlotter(
        y_true=y_true,
        y_pred=y_pred,
        area_weights=area_weights,
        save_path=tmp_path,
        test_indices=test_indices,
        colour_dict=colour_dict,
        y_pred_std=y_pred_std,
    )

    np.testing.assert_allclose(plotter.sst_diff_df["model1"], [1.75, 2.5])
    np.testing.assert_allclose(plotter.sst_diff_df["model2"], [-1.25, -1.25])
    np.testing.assert_allclose(plotter.diff_dict["model1"], y_pred["model1"] - y_true)

    plotter.plot(individual=False, show_std=False)
    plotter.plot(individual=True, show_std=True)

    assert (tmp_path / "area_weighted_mean_error_all_models.png").is_file()
    assert (tmp_path / "area_weighted_mean_error_model1.png").is_file()
    assert (tmp_path / "area_weighted_mean_error_model2.png").is_file()
