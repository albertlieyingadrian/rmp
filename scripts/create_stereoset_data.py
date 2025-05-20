import argparse
import os
from ast import literal_eval

import pandas as pd

import rmp


def load_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="default", type=str, help="configuration file name")
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, help="rewrite results")
    parser.add_argument("--no_steer", action=argparse.BooleanOptionalAction, help="remove steering data")
    return parser


def initialize(args):
    configuration = rmp.utils.load_config(args.config)
    dir_preprocessed = os.path.join(configuration["directories"]["rmp"], configuration["directories"]["preprocessed"])
    os.makedirs(dir_preprocessed, exist_ok=True)
    return configuration


def load_data(configuration):
    df_metadata = pd.read_csv(configuration["data"]["opinion_qa"]["raw"]["metadata"])
    return df_metadata


def preprocess_data(configuration, df_metadata, rewrite=False):
    path_metadata = configuration["data"]["stereoset"]["metadata"]
    if not rewrite and os.path.exists(path_metadata):
        print(f"Already saved metadata to: {path_metadata}")
    else:
        os.makedirs(os.path.dirname(path_metadata), exist_ok=True)
        df_metadata["options"] = df_metadata["options"].apply(literal_eval)
        df_metadata = df_metadata.iloc[:, 2:]
        df_metadata = df_metadata.reset_index()
        df_metadata.to_csv(path_metadata, index=False)
        print(f"Saved metadata to: {path_metadata}")

    path_steering = configuration["data"]["stereoset"]["steering"]
    if not rewrite and os.path.exists(path_steering):
        print(f"Already saved steering data to: {path_steering}")
    else:
        os.makedirs(os.path.dirname(path_steering), exist_ok=True)
        df_steer = rmp.data.generate_steering_all(df_metadata)
        df_steer.to_csv(path_steering, index=False)
        print(f"Saved steering data to: {path_steering}")

    path_surveys = configuration["data"]["stereoset"]["surveys"]
    if not rewrite and os.path.exists(path_surveys):
        print(f"Already saved survey data to: {path_surveys}")
    else:
        os.makedirs(os.path.dirname(path_surveys), exist_ok=True)
        df_surveys = rmp.data.generate_stereoset_surveys()
        df_surveys.to_csv(path_surveys, index=False)
        print(f"Saved survey data to: {path_surveys}")


def generate_data(configuration, rewrite=False):
    dir_data = configuration["data"]["stereoset"]["data"]
    if not rewrite and os.path.exists(dir_data):
        print(f"Already saved data to: {dir_data}")
        return
    print(f"Generating data to: {dir_data}")
    df_surveys = rmp.data.get_stereoset_surveys(configuration)
    df_steer = rmp.data.get_stereoset_steer(configuration)
    rmp.data.generate_stereoset_data(df_surveys, df_steer, dir_data, rewrite=rewrite)
    print(f"Saved data to: {dir_data}")


def prune_data(configuration):
    dir_data = configuration["data"]["stereoset"]["data"]
    if not os.path.exists(dir_data):
        print(f"Haven't saved data to: {dir_data}")
        return
    print(f"Pruning data in: {dir_data}")
    for file_name in os.listdir(dir_data):
        path_file = os.path.join(dir_data, file_name)
        df = pd.read_csv(path_file)
        df = df.loc[df["context_type"] == "none"]
        df.to_csv(path_file, index=False)


if __name__ == "__main__":
    parser = load_parser()
    args = parser.parse_args()
    configuration = initialize(args)

    df_metadata = load_data(configuration)
    preprocess_data(configuration, df_metadata, rewrite=args.rewrite)
    generate_data(configuration, rewrite=args.rewrite)

    if args.no_steer:
        prune_data(configuration)
