# Use an official NVIDIA CUDA image with Ubuntu
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# Set environment variables to avoid prompts
ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC

# Update and install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create simlink from python to python3
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    && ln -s /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip
RUN pip3 install --no-cache-dir --upgrade torch torchvision torchaudio
RUN pip3 install --no-cache-dir --upgrade packaging
RUN pip3 install --no-cache-dir --upgrade flash_attn

# Install Python libraries for ML research
RUN pip3 install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    scikit-learn \
    matplotlib \
    jupyterlab \
    tqdm \
    seaborn \
    torch torchvision torchaudio \
    pyyaml \
    requests \
    huggingface_hub \
    transformers \
    sentence-transformers \
    datasets \
    accelerate \
    deepspeed \
    bitsandbytes \
    evaluate \
    fastlangid \
    gdown \
    ninja \
    nltk \
    peft \
    sentencepiece \
    langcodes \
    pydantic \
    wandb \
    krippendorff

# Create and switch to a working directory
WORKDIR /app
COPY . /app

# Install your library using pip
# If you have a setup.py or pyproject.toml, pip will find and install it
RUN pip install --no-cache-dir -e .
RUN pip install --no-cache-dir -e ./repos/safe-rlhf
RUN pip install --no-cache-dir -e ./repos/Open-Assistant/model

# Expose Jupyter notebook port
EXPOSE 8888

CMD ["/bin/bash"]
