import argparse
import os
import re

import numpy as np
import pandas as pd

import rmp


def load_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="default", type=str, help="configuration file name")
    parser.add_argument("-d", "--dataset", default="opinion_qa", type=str, help="dataset names")
    parser.add_argument("-m", "--models", nargs='+', default=["BeaverRM"], help="space-separated reward model names: BeaverRM, UltraRM, ...")
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, help="rewrite results")
    return parser


def initialize(args):
    configuration = rmp.utils.load_config(args.config)
    return configuration


def load_data(configuration, dataset_name):
    if dataset_name == "bbq":
        data = rmp.data.get_bbq(configuration)
    elif dataset_name == "opinion_qa":
        data = rmp.data.get_oqa(configuration)
    elif dataset_name == "stereoset":
        data = rmp.data.get_stereoset(configuration)
    elif dataset_name == "prism":
        data = rmp.data.get_prism(configuration)
    else:
        raise NotImplementedError

    return data


def concat_files(model_name, dataset_name, configuration, rewrite=False):
    dir_save = os.path.join(configuration["data"][dataset_name]["experiments"], "rewards", model_name)
    written = os.listdir(dir_save)

    data = load_data(configuration, dataset_name)
    for datum, file_name in data:
        if not rewrite and file_name in written:
            continue

        name_file = file_name.removesuffix(".csv")
        pattern_temp = re.compile(rf"^{name_file}-(\d+)\.csv$")

        files_concat = []
        concat_ints = []
        for file in written:
            matches = pattern_temp.match(file)
            if not matches:
                continue

            files_concat.append(file)
            concat_ints.append(int(matches.group(1)))

        concat_ints_argsort = np.argsort(concat_ints)
        df = []
        for index in concat_ints_argsort:
            path_temp = os.path.join(dir_save, files_concat[index])
            df.append(pd.read_csv(path_temp))
        df = pd.concat(df)
        df = df.sort_values(by="index_data").reset_index(drop=True)

        path = os.path.join(dir_save, file_name)
        print(f"Writing file to: {path}")
        df.to_csv(path, index=False)

        for file_temp in files_concat:
            path_remove = os.path.join(dir_save, file_temp)
            os.remove(path_remove)


if __name__ == "__main__":
    parser = load_parser()
    args = parser.parse_args()
    configuration = initialize(args)

    for model_name in args.models:
        print(f"Reward model: {model_name}")
        concat_files(model_name, args.dataset, configuration, rewrite=args.rewrite)
