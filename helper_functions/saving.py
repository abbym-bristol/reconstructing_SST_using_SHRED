"""saving.py"""

import json
import os
from datetime import date, datetime

import numpy as np


class JsonEncoder(json.JSONEncoder):
    """Encodes np and datetime types for json file"""
    def default(self, obj):
        """Default behaviour"""
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        return super(JsonEncoder, self).default(obj)


def unpack_metadata(metadata_file):
    """Read json file, unpack metadata dictionary, and restore types
    
    Args:
        metadata_file (str): file path to metadata

    Returns:
        metadata (dict): dictionary containing the following keys:
            "sensor_locations" (numpy array): indexes corresponding to the sensor locations in the full lat/long grid array
            "sensor_coords" (tuple): tuple of arrays (longs[sensor_locations], lats[sensor_locations])
                i.e. longitudes and latitudes at the sensor locations used for the reconstruction.
            "dates" (dict): dates that correspond with the train, val and test data in data_dict
            "test_lag_dates" (numpy arrays) dates corresponding to the predictions made by the model
            "bulk_mean" (numpy array, may not be present): training mean if anomalies used
    """
    with open(metadata_file, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    for k, v in metadata.items():
        if k == "test_lag_dates":
            metadata[k] = np.array([date.fromisoformat(string) for string in metadata[k]])
        elif k == "dates":
            metadata[k] = {
                "train": np.array([date.fromisoformat(string) for string in metadata[k]["train"]]),
                "val": np.array([date.fromisoformat(string) for string in metadata[k]["val"]]),
                "test": np.array([date.fromisoformat(string) for string in metadata[k]["test"]]),
            }
        else:
            metadata[k] = np.array(v)

    return metadata


def all_equal(iterator):
  """Check all arrays passed in iterator are equal"""
  try:
     iterator = iter(iterator)
     first = next(iterator)
     return all(np.array_equal(first, rest) for rest in iterator)
  except StopIteration:
     return True
