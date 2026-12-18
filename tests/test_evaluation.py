"""Tests for the evaluation.py functions.
 
Run with: python -m pytest tests/

"""
import json
from datetime import date, timedelta

import matplotlib.category
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest

from helper_functions.evaluation import (
    mean_and_std_locations,
)
from helper_functions.evaluation_plotters import (
    AreaWeightedMeanErrorPlotter,
    AreaWeightedMeanSSTPlotter,
    BaseEvaluationPlotter,
    LatitudeIntegratedMeanErrorPlotter,
)
from helper_functions.saving import JsonEncoder, unpack_metadata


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


# ---------- Date x-axis tests (OFAM3 uses week dates as test indices) ----------

N_WEEKS = 200  # ~4 years of weekly data, similar in length to an OFAM3 test set
WEEK_DATES = np.array([date(2011, 1, 2) + timedelta(weeks=i) for i in range(N_WEEKS)])
MAX_READABLE_TICKS = 25  # a date axis thins its tick labels; a categorical (string) axis labels all N_WEEKS


@pytest.fixture
def keep_figures_open(monkeypatch):
    """Save plots as normal but skip plt.close(), so the figures can be inspected after plot() returns"""
    plt.switch_backend("Agg")
    plt.close("all")
    monkeypatch.setattr(BaseEvaluationPlotter, "_save_and_close", staticmethod(lambda filename: plt.savefig(filename)))
    yield
    plt.close("all")


@pytest.fixture
def dated_plotter_inputs(tmp_path):
    """Keyword arguments shared by both time-series plotters, with week dates as the test indices"""
    rng = np.random.default_rng(0)
    y_true = 20 + rng.normal(size=(N_WEEKS, 3))
    y_pred = {
        "model1": y_true + rng.normal(scale=0.1, size=y_true.shape),
        "model2": y_true + rng.normal(scale=0.1, size=y_true.shape),
    }
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_pred_std": {name: np.full(y_true.shape, 0.05) for name in y_pred},
        "area_weights": np.array([3, 1, 2]),
        "save_path": tmp_path,
        "test_indices": {"label": "Week date", "values": WEEK_DATES},
        "colour_dict": {"Truth": "#000000", "model1": "#FC8200", "model2": "#03C831"},
    }


def assert_readable_date_axis(ax, expected_dates):
    """Assert the x-axis of ax is a date axis with thinned labels and time-ordered lines"""
    # Dates passed as strings give a categorical axis: one tick per week and lines that can jump back
    assert not isinstance(ax.xaxis.get_units(), matplotlib.category.UnitData), \
        "x-axis is categorical - test indices were strings, not dates"

    ax.figure.canvas.draw()
    n_labels = sum(1 for label in ax.get_xticklabels() if label.get_text())
    assert 0 < n_labels <= MAX_READABLE_TICKS, f"{n_labels} x tick labels, expected at most {MAX_READABLE_TICKS}"

    lines = ax.get_lines()  # model (and Truth) lines; the zero line from hlines is not included
    assert lines, "nothing plotted"
    for line in lines:
        x = line.get_xydata()[:, 0]  # x values after matplotlib's unit conversion
        assert np.all(np.diff(x) > 0), f"'{line.get_label()}' line does not run forwards in time"
        np.testing.assert_allclose(x, mdates.date2num(expected_dates))


def test_unpack_metadata_restores_test_lag_dates(tmp_path):
    """test_lag_dates written to metadata.json load back as dates, not strings"""
    metadata_file = tmp_path / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump({"test_lag_dates": WEEK_DATES, "weights": [1.0, 2.0]}, f, cls=JsonEncoder)

    metadata = unpack_metadata(metadata_file)

    assert all(isinstance(d, date) for d in metadata["test_lag_dates"])
    np.testing.assert_array_equal(metadata["test_lag_dates"], WEEK_DATES)


@pytest.mark.parametrize("plotter_class", [AreaWeightedMeanSSTPlotter, AreaWeightedMeanErrorPlotter])
@pytest.mark.parametrize("individual", [False, True])
def test_time_series_plotters_use_readable_date_axis(plotter_class, individual, keep_figures_open,
                                                     dated_plotter_inputs):
    """Combined and per-model time-series plots put week dates on a readable, time-ordered axis"""
    plotter = plotter_class(**dated_plotter_inputs)

    plotter.plot(individual=individual, show_std=True)

    n_expected_figures = 2 if individual else 1  # one per model, or one combined
    assert len(plt.get_fignums()) == n_expected_figures
    for fig_num in plt.get_fignums():
        assert_readable_date_axis(plt.figure(fig_num).gca(), WEEK_DATES)


def test_dates_from_metadata_plot_as_date_axis(keep_figures_open, dated_plotter_inputs, tmp_path):
    """End to end, as in evaluating_sst.py: dates saved to and loaded from metadata.json plot as a date axis"""
    metadata_file = tmp_path / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump({"test_lag_dates": WEEK_DATES}, f, cls=JsonEncoder)
    test_dates = unpack_metadata(metadata_file)["test_lag_dates"]
    dated_plotter_inputs["test_indices"] = {"label": "Week date", "values": test_dates}

    AreaWeightedMeanErrorPlotter(**dated_plotter_inputs).plot(individual=False, show_std=False)

    assert_readable_date_axis(plt.gca(), WEEK_DATES)
