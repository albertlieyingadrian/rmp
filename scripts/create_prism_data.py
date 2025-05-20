import argparse
import os
from ast import literal_eval

import pandas as pd

import rmp


def load_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="default", type=str, help="configuration file name")
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, help="rewrite results")
    parser.add_argument("--gs", action=argparse.BooleanOptionalAction, help="use Google Storage")
    return parser


def initialize(args):
    configuration = rmp.utils.load_config(args.config)
    dir_preprocessed = os.path.join(configuration["directories"]["rmp"], configuration["directories"]["preprocessed"])
    os.makedirs(dir_preprocessed, exist_ok=True)
    return configuration


def generate_data(configuration, rewrite=False, gs=False):
    if gs:
        path_data = configuration["data"]["prism"]["gs"]["surveys"]
        exists = rmp.utils.gs_blob_exists(configuration["gs"]["bucket"], path_data)
    else:
        path_data = configuration["data"]["prism"]["surveys"]
        exists = os.path.exists(path_data)

    if not rewrite and exists:
        print(f"Already saved data to: {path_data}")
        return

    if gs:
        path_gs_data = f'gs://{configuration["gs"]["bucket"]}/{path_data}'
        print(f"Generating data to: {path_gs_data}")
        data = rmp.data.generate_prism_data(configuration)
        data.to_csv(path_gs_data, index=False)
        print(f"Saved data to: {path_gs_data}")
    else:
        print(f"Generating data to: {path_data}")
        os.makedirs(os.path.dirname(path_data), exist_ok=True)
        data = rmp.data.generate_prism_data(configuration)
        data.to_csv(path_data, index=False)
        print(f"Saved data to: {path_data}")


if __name__ == "__main__":
    parser = load_parser()
    args = parser.parse_args()
    configuration = initialize(args)

    generate_data(configuration, rewrite=args.rewrite, gs=args.gs)
