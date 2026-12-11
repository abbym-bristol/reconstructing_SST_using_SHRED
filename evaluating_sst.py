"""evaluating_sst.py

Usage: python evaluating_sst.py [-h] [-w] [-f FILEPATH] [-l LAGS] [-r {world,NA,GS}] [-p {random,QR}] version {OFAM3,NOAA} models num_sensors

Note: bold variables are the same for all locations and models
"""
# Standard imports
import argparse
import os
from glob import glob

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np

# Local imports
from helper_functions.evaluation import evaluate_metrics, metric_weighting
from helper_functions.saving import unpack_metadata
from reconstructing_sst import list_of_strings

plt.rcParams.update({'font.size': 16})

# Global variables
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

    # Extract weights (regardless if they will be used) and latitude coordinates across the full-field reconstruction
    exp_metadata = unpack_metadata(results_path+"/metadata.json")
    WEIGHTS = exp_metadata["weights"]
    LATS = exp_metadata["lats"]
    test_dates = exp_metadata["test_lag_dates"]
    # Set test indicies - x-axis for plots
    if args.dataset == "NOAA":
        TEST_INDICES = {"values": np.arange(len(test_dates)), "label": "Week index"}
    elif args.dataset == "OFAM3":
        TEST_INDICES = {"values": test_dates, "label": "Week date"}
    # else not needed, because of args restriction

    # Load ground truth
    GROUND_TRUTH = np.load(results_path+"/truth.npy")

    # Get paths for reconstructions produced for each variation in sensor locations
    seed_paths = [f for f in sorted(glob(os.path.join(results_path, "*/")))]
    seeds = [os.path.basename(os.path.normpath(path)) for path in seed_paths]

    model_seed_var = {}
    model_seed_relative_errors = {}
    for i, path in enumerate(seed_paths):
        # ---------- Variance + relative error ----------
        model_seed_var[seeds[i]] = {}  #  per‑seed within‑seed variance
        model_seed_relative_errors[seeds[i]] = {}
        metric_weights = metric_weighting(arg_weighting=args.weighted, weights=WEIGHTS)

        print(f"Variance calculation for experiment with seed={seeds[i]}: {path}")

        for model_type in args.models:
            print(f"MODEL: {model_type}")
            test_recons = np.load(f"{path}/{model_type}/recons.npy")
            metrics = evaluate_metrics(y_true=GROUND_TRUTH, y_pred=test_recons, weights=metric_weights, print_results=False)

            model_seed_var[seeds[i]][model_type] = metrics["variance"]
            print(f"{model_type} test variance: {metrics["variance"]:.4f}")

            rel_err = np.linalg.norm(test_recons - GROUND_TRUTH) / np.linalg.norm(GROUND_TRUTH)
            model_seed_relative_errors[seeds[i]][model_type] = rel_err
            print(f"{model_type} test relative reconstruction error: {rel_err:.4f}")

    # ---------- Seed‑level robustness analysis ----------
    # For each model, compute the variance of relative errors across all seeds.
    model_seed_variance_across_seeds = {}   # e.g., {model: variance_across_seeds}

    for model_type in args.models:
        # Collect relative errors across seeds
        seed_errors = [model_seed_relative_errors[s][model_type] for s in seeds]
        # If only one seed, variance is 0 (but we have multiple seeds)
        if len(seed_errors) > 1:
            model_seed_variance_across_seeds[model_type] = np.var(seed_errors)
        else:
            model_seed_variance_across_seeds[model_type] = 0.0

        # Now you can report or store these values:
        print(f"Model {model_type} seed‑level variance (across seeds): {model_seed_variance_across_seeds[model_type]}")
