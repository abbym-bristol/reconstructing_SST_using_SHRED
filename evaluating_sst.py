"""evaluating_sst.py"""
# Standard imports
import argparse
import os
import random
from glob import glob

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np

# Local imports
from helper_functions.evaluation import (
    evaluate_metrics,
    mean_and_std_locations,
    metric_weighting,
    plot_area_weighted_mean_error,
    plot_area_weighted_mean_SST,
    plot_latitude_integrated_mean_error,
)
from helper_functions.saving import unpack_metadata
from reconstructing_sst import list_of_strings

np.random.seed(42)
random.seed(42)

plt.rcParams.update({'font.size': 16})

# Global variable
VALID_MODELS = {"SHRED-LSTM", "SHRED-GRU", "SDN", "POD", "RBFI"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Required (standard)
    parser.add_argument("version", help="Version indicator (str) for saving, e.g. the date in format 051026")
    parser.add_argument("dataset", help="Dataset type to use", choices=["OFAM3", "NOAA"])
    parser.add_argument("models", help="List of model types to train; choices are SHRED-LSTM,SHRED-GRU,SDN,POD,RBFI. Format as comma separated string (with no spaces)", type=list_of_strings)
    parser.add_argument("num_sensors", help="Number of synthetic sensors to use, integer", type=int)

    # Optional - Bool flags
    parser.add_argument("-w", "--weighted", action="store_true", help="Use area weighted metrics in evaluation if this flag is used")

    # Optional - defaults set
    parser.add_argument("-f", "--filepath", help="File path to save results under",
                        default="Reconstructions/Static/")
    parser.add_argument("-l", "--lags", help="Lags (sequence length in weeks)", default=52, type=int)
    parser.add_argument("-r", "--area", help="Area of ocean to use", default="NA", choices=["world", "NA", "GS"])
    parser.add_argument("-p", "--sensor_placement", help="Type of sensor placement to use; choices are random or QR", choices=["random", "QR"], default="random")
    

    args = parser.parse_args()

    unknown = set(args.models) - VALID_MODELS
    if unknown:
        parser.error(f"Unknown model(s): {', '.join(sorted(unknown))}. Choose from {sorted(VALID_MODELS)}")

    # ---------- Set up ----------
    exp_path = f"{args.dataset}/{args.area}/{args.sensor_placement}/{args.version}_n{args.num_sensors}_l{args.lags}"
    print(f"EXPERIMENT: {exp_path}")
    results_path = os.path.join(args.filepath, exp_path)
    print(results_path)

    # Extract weights (regardless if they will be used), latitude and longitude coordinates across the full-field reconstruction
    exp_metadata = unpack_metadata(results_path+"/metadata.json")
    weights = exp_metadata["weights"]
    lats = exp_metadata["lats"]

    # Get paths for reconstructions produced for each variation in sensor locations
    loc_paths = [f for f in sorted(glob(os.path.join(results_path, "*/")))]

    metrics_dict = {}
    test_recons_dict = {}

    for model_type in args.models:
        r2 = []
        mae = []
        mse = []
        loc_recons = {}
        for path in loc_paths:
            ground_truth = np.load(path+"/truth.npy")
            
            test_recons = np.load(f"{path}/{model_type}/recons.npy")
            loc_recons[os.path.basename(os.path.normpath(path))] = test_recons

            # ---------- Metrics ----------
            metric_weights = metric_weighting(arg_weighting=args.weighted, weights=weights)
            
            metrics = evaluate_metrics(y_true=ground_truth, y_pred=test_recons, weights=metric_weights, print_results=False)
            r2.append(metrics["R2"])
            mse.append(metrics["MSE"])
            mae.append(metrics["MAE"])
        
        test_recons_dict[model_type] = loc_recons

        # Combine for all models
        metrics_dict[model_type] = {
            "R2": f"{np.mean(r2):.4f} +/- {np.std(r2):.4f}",
            "MSE": f"{np.mean(mse):.4f} +/- {np.std(mse):.4f}",
            "MAE": f"{np.mean(mae):.4f} +/- {np.std(mae):.4f}"
            }
        
    # Print for all models
    print(metrics_dict)

    # ---------- Area-weighted evaluations: FOR EACH SENSOR LOC ----------
    for path in loc_paths:
        # Set test indices for plotting (either int index or dates)
        metadata = unpack_metadata(path+"/metadata.json")
        test_dates = metadata["test_lag_dates"]
        num_timesteps = len(np.load(f"{path}/{args.models[0]}/recons.npy"))  # just read first models reconstruction, to find len test set
        # TODO - is there a way to store this as metadata?

        if args.dataset == "NOAA":
            test_indices = {"values": np.arange(num_timesteps), "label": "Week index"}
        elif args.dataset == "OFAM3":
            test_indices = {"values": test_dates, "label": "Week date"}
        # else not needed, because of args restriction

        # Sort test reconstructions into dicts
        test_recons = {}
        for model_type, recons in test_recons_dict.items():
            loc_name = os.path.basename(os.path.normpath(path))
            test_recons[model_type] = recons[loc_name]

        # Get ground truth for location
        ground_truth = np.load(path+"/truth.npy")

        # ---------- Area-weighted mean SST over time ----------
        plot_area_weighted_mean_SST(y_pred=test_recons, y_true=ground_truth, area_weights=weights,
                                    save_path=path, test_indices=test_indices)

        # ---------- Area-weighted mean error in SST over time ----------
        error = plot_area_weighted_mean_error(y_pred=test_recons, y_true=ground_truth, area_weights=weights,
                                                   save_path=path, test_indices=test_indices)

        # ---------- Latitude-integrated mean error in SST ----------
        plot_latitude_integrated_mean_error(area=args.area, diff_dict=error, lats=lats, save_path=path)


    # ---------- Area-weighted evaluations: SUMMARY FOR ALL SENSOR LOCS ----------
    mean_test_recons, std_test_recons = mean_and_std_locations(test_recons_dict)
    # BUG - Assuming ground truth is the same for all locations..... is it?
    # if it is (which it should be) then why are we saving a seperate truth for each loc, just save one for all
    # consequence of reconstructing_sst.py set up where remake windows for each loc seperately, even though slicing isn't impacted

    # ALSO ASSUMING TEST INDICES ARE THE SAME......

    plot_area_weighted_mean_SST(y_pred=mean_test_recons, y_true=ground_truth, area_weights=weights,
                                save_path=results_path, test_indices=test_indices, y_pred_std=std_test_recons)
    error = plot_area_weighted_mean_error(y_pred=mean_test_recons, y_true=ground_truth, area_weights=weights,
                                               save_path=results_path, test_indices=test_indices, y_pred_std=std_test_recons)
    plot_latitude_integrated_mean_error(area=args.area, diff_dict=error, lats=lats,
                                        save_path=results_path, diff_std_dict=std_test_recons)
