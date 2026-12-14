"""reconstructing_sst.py

usage: python reconstructing_sst.py [-h] [-a] [-w] [-f FILEPATH] [-d HIDDEN_DIM] [-l LAGS] [-r {world,NA,GS}] [-p {random,QR}] [-n NUM_SENSOR_LOCS] version {OFAM3,NOAA} models num_sensors

Datasets:

NOAA: 
- Weekly mean sea-surface temperature at 1° resolution, as given by the NOAA Optimum Interpolation SST V2 dataset [1]
- specifically, using the version taken from the Williams et al. pyshred implementation [2]

OFAM3: 
- ME4OH full-field dataset at 1/4° resolution generated from the OFAM3 numerical model [3].

Models:
- Static SHRED & SDN from [4, 5]
- gappy POD: Partially adapted from qr_place in [4]
- RBF Interpolation: using scipy implementation

"""

# Standard imports
import argparse
import json
import os
import random

# Third-party imports
import numpy as np
import torch

# Local imports
from helper_functions.area_weighting import LatLongGrid, infer_resolution
from helper_functions.pod import svd_basis
from helper_functions.preprocess_data import (
    load_dataset,
    place_sensors,
    split_normalise,
)
from helper_functions.reconstructions import (
    pod_reconstructions,
    rbfi_reconstructions,
    select_num_modes,
    shred_sdn_reconstructions,
)
from helper_functions.saving import JsonEncoder
from helper_functions.windows import build_sensor_windows, get_window_indexes

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

VALID_MODELS = {"SHRED-LSTM", "SHRED-GRU", "SDN", "POD", "RBFI"}

# Define a custom argument type for a list of strings
def list_of_strings(arg):
    """Split list of strings into a list"""
    return arg.split(',')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Required (standard)
    parser.add_argument("version", help="Version indicator (str) for saving, e.g. the date in format 051026")
    parser.add_argument("dataset", help="Dataset type to use", choices=["OFAM3", "NOAA"])
    parser.add_argument("models", help="List of model types to train; choices are SHRED-LSTM,SHRED-GRU,SDN,POD,RBFI. Format as comma separated string (with no spaces)", type=list_of_strings)
    parser.add_argument("num_sensors", help="Number of synthetic sensors to use, integer", type=int)

    # Optional - Bool flags
    parser.add_argument("-a", "--anomaly", action="store_true", help="Use anomalies to train if this flag is used")
    parser.add_argument("-w", "--weighted", action="store_true", help="Use area weighted loss functions in training if this flag is used")

    # Optional - defaults set
    parser.add_argument("-f", "--filepath", help="File path to save results under",
                        default="Reconstructions/Static/")
    parser.add_argument("-d", "--hidden_dim", help="Hidden dimension for sequence model", type=int, default=128)
    parser.add_argument("-l", "--lags", help="Lags (sequence length in weeks)", default=52, type=int)
    parser.add_argument("-r", "--area", help="Area of ocean to use", default="NA", choices=["world", "NA", "GS"])
    parser.add_argument("-p", "--sensor_placement", help="Type of sensor placement to use; choices are random or QR", choices=["random", "QR"], default="random")
    parser.add_argument("-n", "--num_sensor_locs", help="Number of sensor locations to run experiment over", default=10, type=int)
    

    args = parser.parse_args()

    unknown = set(args.models) - VALID_MODELS
    if unknown:
        parser.error(f"Unknown model(s): {', '.join(sorted(unknown))}. Choose from {sorted(VALID_MODELS)}")

    # ---------- Shared set up (identical for every model) ----------
    exp_directory = f"{args.filepath}{args.dataset}/{args.area}/{args.sensor_placement}/{args.version}_n{args.num_sensors}_l{args.lags}"
    os.makedirs(exp_directory, exist_ok=True)

    # Load data once for all sensor locs
    data, lats, longs, dates = load_dataset(args.area, args.dataset)
    num_points = len(lats)

    # Formulate weights for experiment (specific to dataset used)
    resolution = infer_resolution(lats)
    grid = LatLongGrid(args.area, resolution)
    weights = grid.get_area_weights(lats, longs)
    # NOTE: not mean-1 normalised so weighted losses will be on a different scale to the unweighted ones

    # Split and normalise data (and get POD basis)
    pp_data, dates_dict, norm_model, bulk_mean, train_data = split_normalise(anomaly=args.anomaly, data=data, dates=dates)
    U = svd_basis(train_data)  # Get POD basis from unnormalised training data, not restricted to set number of modes
    print(f"\tTrain/val/test lengths: {len(pp_data["train"])}/{len(pp_data["val"])}/{len(pp_data["test"])}")

    # Get indexes for windows of data once, so it cannot differ between models and sensor locations
    window_idx = {split: get_window_indexes(data_split=pp_data[split], dates=dates_dict[split], lags=args.lags)
                   for split in ("train", "val", "test")}

    # Ground truth is computed and saved once, so it cannot differ between models and sensor locations
    ground_truth = {split: pp_data[split][window_idx[split]["end_idxs"]]
                    for split in ("train", "val", "test")}
    test_ground_truth_inv = norm_model.inverse_transform(ground_truth["test"])
    print("\tSaving test set ground truth under: ", exp_directory)
    np.save(f"{exp_directory}/truth", test_ground_truth_inv)

    # Save metadata
    exp_metadata = {
        "trained using area weighted loss": args.weighted,
        "weights": weights,
        "lats": lats,
        "longs": longs,
        "dates": dates_dict,
        "test_lag_dates": window_idx["test"]["end_dates"]
    }
    if bulk_mean is not None:
        exp_metadata["bulk_mean"] = bulk_mean

    print("\tSaving metadata under: ", exp_directory)
    with open(f"{exp_directory}/metadata.json", 'w', encoding='utf-8') as f:
        json.dump(exp_metadata, f, cls=JsonEncoder)

    # Set weights for training (None if area-weighting not desired)
    if args.weighted:
        print("\tLoss function (SHRED and SDN) will be area weighted")
    else:
        print("\tLoss function (SHRED and SDN) will NOT be area weighted")
        weights = None

    # ---------- Repeat over different sensor locations ----------

    for i in range(args.num_sensor_locs):
        print(f"Training models for location {i}/{args.num_sensor_locs}")
        # ---------- Shared set up (identical for every location) ----------
        # Make directory
        loc_directory = f"{exp_directory}/loc_{i}"
        os.makedirs(loc_directory, exist_ok=True)

        # Get sensor locations + coordinates
        sensor_locs, sensor_coords = place_sensors(data=data, lats=lats, longs=longs, num_sensors=args.num_sensors,
                                                   sensor_placement=args.sensor_placement, train_data=train_data)

        # One set of windows for every split; every model takes a view of these
        windows = {split: build_sensor_windows(data_split=pp_data[split], lags=args.lags, sensor_locations=sensor_locs,
                                               end_idxs=window_idx[split]["end_idxs"], truth=ground_truth[split])
                                               for split in ("train", "val", "test")}
    
        loc_metadata = {
            "sensor_locations": list(sensor_locs),
            "sensor_coords": list(sensor_coords)
        }
        print("\tSaving metadata under: ", loc_directory)
        with open(f"{loc_directory}/metadata.json", 'w', encoding='utf-8') as f:
            json.dump(loc_metadata, f, cls=JsonEncoder)

        # ---------- Model reconstructions ----------
        for model_type in args.models:
            # Storage
            model_directory = os.path.join(loc_directory, model_type)
            print(f"\tTraining {model_type}...")
            
            os.makedirs(model_directory, exist_ok=True)

            # Train model and produce reconstructions
            if model_type in ["SHRED-LSTM", "SHRED-GRU", "SDN"]:
                recons_norm = shred_sdn_reconstructions(windows, hidden_dim=args.hidden_dim, model_type=model_type,
                                                        num_sensors=args.num_sensors, num_points=num_points, weights=weights)
            elif model_type == "POD":
                best_r, val_errors = select_num_modes(val_windows=windows["val"], num_sensors=args.num_sensors, pod_basis=U,
                                                      sensor_locations=sensor_locs, sensor_placement=args.sensor_placement)
                pod_metadata = {
                    "num_modes": best_r,
                    "val_errors": val_errors
                }
                print("\tSaving metadata under: ", loc_directory)
                with open(f"{model_directory}/pod_metadata.json", 'w', encoding='utf-8') as f:
                    json.dump(pod_metadata, f, cls=JsonEncoder)

                recons_norm = pod_reconstructions(windows=windows["test"], num_modes=best_r, num_sensors=args.num_sensors, 
                                                  pod_basis=U, sensor_locations=sensor_locs, sensor_placement=args.sensor_placement)
            elif model_type == "RBFI":
                recons_norm = rbfi_reconstructions(windows["test"], lats=lats, longs=longs, sensor_coords=sensor_coords)
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            test_recons = norm_model.inverse_transform(recons_norm)
            print("\tSaving results under: ", model_directory)
            np.save(f"{model_directory}/recons", test_recons)

            rel_err = np.linalg.norm(test_recons - ground_truth["test"]) / np.linalg.norm(ground_truth["test"])
            print(f"\t{model_type} test relative reconstruction error: {rel_err:.4f}")

"""
References:
[1] NOAA dataset origin, https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.html

[2] Jan P Williams, pyshred repository, NOAA SST dataset, https://github.com/Jan-Williams/pyshred/blob/main/Data/SST_data.mat

[3] CSIRO ME4OH OFAM3 dataset, v9, https://data.csiro.au/collection/csiro%3A60826v9

[4] Jan P Williams, pyshred repository, SHRED and SDN model implementations, https://github.com/Jan-Williams/pyshred/blob/main/models.py

[5] Jan P Williams, Olivia Zahn, and J Nathan Kutz. Sensing with shallow recurrent decoder networks. 
Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences, 480(2298), 2024,
https://royalsocietypublishing.org/rspa/article/480/2298/20240054/66770/.
"""
