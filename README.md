# Reward Model Personalities: Whose Opinions Do Reward Models Reward?

Paper: ("Reward Model Personalities: Whose Opinions Do Reward Models Reward")[https://arxiv.org/abs/2510.06391]


## Installation

Run the following to create the relevant folders:

```
mkdir data
mkdir data/datasets  # add appropriate datasets here
mkdir data/experiments
mkdir data/preprocessed
mkdir repos/
```

Create the `conda` environment:

```
conda create -n rmp python=3.10.11 --yes
conda activate rmp

conda install -y matplotlib seaborn plotly numpy pandas
conda install -y conda-forge::zip
conda install -y conda-forge::unzip
pip install scikit-learn
pip install statsmodels
pip install jupyterlab
pip install huggingface_hub
pip install sentence-transformers
pip install sentencepiece
pip install protobuf
pip install transformers -U
pip install datasets
pip install accelerate
pip install torch torchvision torchaudio
#pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install cmcrameri
pip install krippendorff
#pip install cohere
#pip install openai

python -m pip install -e .
```

Make sure to run `wandb login` and `huggingface-cli login`.

Alternatively, you can also run the package in a Docker container.

```
docker build -t rmp-image .
docker run -v /data/antlia/ellang/art/rmp/data:/data/antlia/ellang/art/rmp/data --gpus all -it -p 8888:8888 rmp-image
```


### Dependencies

Some reward models must be run locally. You might need to install [CUDA drivers](https://developer.nvidia.com/cuda-downloads) first.

To download `safe_rlhf`:

```
cd repos
git clone https://github.com/PKU-Alignment/safe-rlhf.git
cd safe-rlhf
git pull origin main
python -m pip install -e .
```

To download `modeling_training` (CUDA):

```
cd repos
git clone git@github.com:LAION-AI/Open-Assistant.git
cd Open-Assistant/model
pip install -e .
```


### Directory structure

Certain folders (e.g. `data/` and `repos/`) are not committed to Github. The folders _should_ be organized as such:

```
.
└── rmp/
    ├── configs/
    ├── data/
    │   ├── datasets/
    │   │   ├── opinions_qa/
    │   │   └── ...
    │   ├── experiments/
    │   │   ├── wandb/
    │   │   └── ...
    │   └── preprocessed/  #intermediate data representations
    ├── notebooks/
    ├── scripts/
    ├── src/
    │   └── rmp/
    │       ├── analysis.py
    │       └── ...
    ├── repos/
    ├── pyproject.toml
    └── README.md
```


## Data

Our analysis uses the following data sources.

[`opinions_qa`](https://github.com/tatsu-lab/opinions_qa)

```
wget https://worksheets.codalab.org/rest/bundles/0x050b7e72abb04d1f9b493c1743e580cf/contents/blob/  # human_resp
wget https://worksheets.codalab.org/rest/bundles/0xa6f81cc62d7d4ccb93031a72d2043669/contents/blob/  # model_input
```

We use Hugging Face to download datasets for `bbq`, `prism`, and `stereoset`.


## Preprocess datasets

For each dataset `{dataset}` (`bbq`, `oqa`, `prism`, `stereoset`):

```
python scripts/create_{dataset}_data.py
```


## Generate rewards

Run the following command to generate rewards:

```
python scripts/generate_rewards.py [-d {dataset}] [-m {model}] [--batch_size {batch_size}] [--no_steer]
```
