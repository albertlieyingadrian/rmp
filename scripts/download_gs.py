import argparse
import os

import rmp


def load_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default="default", type=str, help="configuration file name")
    parser.add_argument("-d", "--dataset", default="opinion_qa", type=str, help="dataset names")
    parser.add_argument("-m", "--models", nargs='+', default=None, help="space-separated reward model names: BeaverRM, UltraRM, ...")
    parser.add_argument("--rewrite", action=argparse.BooleanOptionalAction, help="rewrite results")
    return parser


def gs_download_files(configuration, dataset_name, model_name, rewrite=False):
    gs_dir_save = f'{configuration["data"][dataset_name]["gs"]["experiments"]}/rewards/{model_name}/'
    print(f"Downloading from GS: {gs_dir_save}")
    written = [b.name for b in rmp.utils.gs_blobs(configuration["gs"]["bucket"], gs_dir_save) if b.name.endswith(".csv")]

    local_dir_results = os.path.join(configuration["data"][dataset_name]["experiments"], "rewards", model_name)
    print(f"Saving rewards to: {local_dir_results}")
    os.makedirs(local_dir_results, exist_ok=True)

    for gs_path in written:
        local_path = os.path.join(local_dir_results, gs_path.split(gs_dir_save)[1])
        if not rewrite and os.path.exists(local_path):
            print(f"Already wrote rewards to: {local_path}")
            return
        rmp.utils.gs_download(configuration["gs"]["bucket"], gs_path, local_path)


if __name__ == "__main__":
    parser = load_parser()
    args = parser.parse_args()
    configuration = rmp.utils.load_config(args.config)
    models = rmp.rewards.REWARD_MODELS.keys() if args.models is None else args.models
    for model_name in models:
        print(f"Data for reward model: {model_name}")
        gs_download_files(configuration, args.dataset, model_name, rewrite=args.rewrite)
