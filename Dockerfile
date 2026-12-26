# PALNet (Depth Based Semantic Scene Completion with Position Importance Aware
# Loss, RA-L 2020): evaluation of the released NYUCAD weights.
#
# Uses the versions of the README: Python 2.7 and PyTorch 0.4.1 (CUDA 9.0 build).
# Python 2.7 matters: SscDataLoader._downsample_label uses "/" as an integer
# division, so under Python 3 the ground truth would be wrong without an error.
#
# Build:
#   docker build -t palnet:demo .
#
# Weights and test set (1 GB download, no login):
#   mkdir -p data && docker run --rm --user "$(id -u):$(id -g)" \
#     -v "$PWD/data:/data" palnet:demo python docker/fetch_data.py /data
#
# Demo (all 654 test images, compares with Table II of the paper):
#   docker run --rm --init --gpus all --shm-size=2g -v "$PWD/data:/data:ro" palnet:demo
#
# Command of the README, unchanged apart from the paths (supported GPU only):
#   docker run --rm --init --gpus all --shm-size=2g -v "$PWD/data:/data:ro" palnet:demo \
#     python ./test.py --data_test=/data/NYUCADtest --batch_size=1 --workers=4 \
#     --resume=/data/PALNet_weights.pth.tar
#
# GPU: CUDA 9.0 supports cards up to the Volta generation; tested on a Pascal
# card. Newer cards (RTX 30 series and later) cannot be used. The demo then runs
# test.py on the CPU (docker/device.py), with the same command. This needs about
# 13 GB of memory and 14 to 20 s per image with 2 cores. A short test on the CPU
# with 25 images (OMP_NUM_THREADS: number of cores to use):
#   docker run --rm --init --shm-size=2g -e DEVICE=cpu -e EVERY=27 \
#     -e OMP_NUM_THREADS=4 -v "$PWD/data:/data:ro" palnet:demo

# ---- stage 1: compile torch_scatter for Python 2.7 (needs nvcc 9.0)
FROM pytorch/pytorch:0.4.1-cuda9-cudnn7-devel AS builder
RUN apt-get update \
 && apt-get install -y --no-install-recommends python2.7 python2.7-dev curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://bootstrap.pypa.io/pip/2.7/get-pip.py -o /root/get-pip.py \
 && /usr/bin/python2.7 /root/get-pip.py "pip==20.3.4" "setuptools==44.1.1" "wheel==0.37.1"
# The PyTorch file (500 MB) is kept for the second stage.
RUN mkdir /wheels \
 && curl -fsSL --retry 5 -C - -o /wheels/torch-0.4.1-cp27-cp27mu-linux_x86_64.whl \
      https://download.pytorch.org/whl/cu90/torch-0.4.1-cp27-cp27mu-linux_x86_64.whl \
 && /usr/bin/python2.7 -m pip install --no-cache-dir --default-timeout=120 \
      numpy==1.16.6 pytest-runner==5.2 /wheels/torch-*.whl
ENV CUDA_HOME=/usr/local/cuda
ENV NVCC_APPEND_FLAGS="-gencode arch=compute_50,code=sm_50 -gencode arch=compute_52,code=sm_52 -gencode arch=compute_60,code=sm_60 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_70,code=compute_70"
# torch_scatter 1.0.4 is the last release for PyTorch 0.4.1. Its setup.py builds
# the CUDA part only when a GPU is visible, which is never so in docker build.
RUN curl -fsSL -o /root/torch_scatter.tar.gz https://files.pythonhosted.org/packages/2d/70/df2bc259d9606f00854ca43b6839f9047ec44900563435e0067584c93864/torch_scatter-1.0.4.tar.gz \
 && echo "ec004d687e47da9d5477407849d815629fc8b571ee87aeeebf6af8ed6f16defc  /root/torch_scatter.tar.gz" | sha256sum -c - \
 && tar -xzf /root/torch_scatter.tar.gz -C /root \
 && cd /root/torch_scatter-1.0.4 \
 && sed -i 's/^if torch.cuda.is_available():/if True:/' setup.py \
 && PATH=/usr/local/cuda/bin:/usr/bin:/bin MAX_JOBS=2 /usr/bin/python2.7 setup.py bdist_wheel -d /wheels

# ---- stage 2: runtime
FROM python:2.7.18-slim-buster
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-cache-dir --default-timeout=120 /wheels/torch-0.4.1-*.whl \
    torchvision==0.2.1 numpy==1.16.6 scipy==1.2.3 scikit-learn==0.20.4 \
    imageio==2.6.1 Pillow==6.2.2 tqdm==4.64.1
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-deps /wheels/torch_scatter-*.whl

WORKDIR /opt/PALNet
COPY . /opt/PALNet
# test.py imports "sscMetrics" but the file is SscMetrics.py.
RUN ln -s SscMetrics.py sscMetrics.py \
 && useradd --create-home --uid 1001 demo
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER demo
CMD ["bash", "docker/run_demo.sh"]
