"""Tests for the evaluation.py functions.
 
Run with: python -m pytest tests/

"""
import numpy as np

from helper_functions.evaluation import (
    mean_and_std_locations,
)
from helper_functions.evaluation_plotters import LatitudeIntegratedMeanErrorPlotter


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
