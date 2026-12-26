---
venue: RAL
year: 2020
repo: UniLauX__PALNet
url: https://github.com/UniLauX/PALNet
commit: f80bcaa
paper: Depth Based Semantic Scene Completion With Position Importance Aware Loss
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/fetch_data.py, docker/device.py, docker/run_and_save.py, docker/evaluate.py, docker/run_demo.sh
base_image: "python:2.7.18-slim-buster (builder stage pytorch/pytorch:0.4.1-cuda9-cudnn7-devel)"
gpu_required: "no (CUDA 9.0 needs a card up to the Volta generation; the demo uses the CPU otherwise)"
data: "downloaded: weights (0.9 MB) and NYUCADtest_npz.zip (977 MB) from the authors' Google Drive; 654 .bin and .png files (45 MB) from the original SSCNet archive"
demo: Runs the unchanged test.py with the released NYUCAD weights on all 654 test images, recomputes the metrics with a separate script and compares both with Table II of the paper
run_command: "docker build -t palnet:demo . && mkdir -p data && docker run --rm --user $(id -u):$(id -g) -v $PWD/data:/data palnet:demo python docker/fetch_data.py /data && docker run --rm --init --gpus all --shm-size=2g -v $PWD/data:/data:ro palnet:demo"
result: success
result_detail: "NYUCAD, 654 images: completion P/R/IoU 87.21/91.68/80.80 (paper 87.2/91.7/80.8), mIoU 46.62 (paper 46.6), all 11 class IoUs within 0.05 points; own metric script gives the same numbers. The README command does not work as published (import name, checkpoint names, data layout)"
fixes: "link sscMetrics.py to SscMetrics.py (wrong case in the import); copy of the checkpoint without the DataParallel prefix module.; .bin and .png files taken from SSCNet because the authors' archive has another layout; torch_scatter 1.0.4 compiled with CUDA 9.0; Python 2.7 kept because of integer divisions"
image_size: 1.41 GB
build_minutes: 35
work_minutes: 248
date: "2026-12-25"
---

## Summary

PALNet predicts a 60x36x60 voxel grid with 12 labels from one depth image. The repository has the network and its
evaluation. The training script and the loss itself are not in it; `SscDataLoader.py` has a mode (`TRAIN_GN`) that computes
per-voxel loss weights from the ground truth. With the authors' released weights and the unchanged
`test.py`, all numbers of the PALNet row of Table II (NYUCAD) are reproduced to within 0.05 points.
Nothing was trained.

The README command does not run from a plain clone: three problems had to be worked around outside the tracked files
(see Steps). The class IoUs of the paper follow a different averaging rule from SSCNet's published evaluation script;
with SSCNet's rule the same predictions give a mIoU of 44.7 instead of 46.6 (see Result).

## Repository

- `test.py`: loads the checkpoint, runs the test set, prints completion P/R/IoU and class IoU; stops without a CUDA GPU.
- `models/PALNet.py`: the network, 222,960 parameters (paper, Table VI: 223.0 k).
- `SscDataLoader.py`: per sample `<name>.bin` (camera pose and labels), `<name>.png` (depth), `<name>.npz` (TSDF).
- `SscMetrics.py`: metrics. No licence file.

## Steps

1. **Links.** Both Google Drive links are public folders. "weights" has `PALNet_weights_NYUCAD.pth.tar` (0.9 MB).
   "NYUCAD" has only a text file with a link to another public folder, with `NYUCADtest_npz.zip` (977 MB) and three more archives
   (NYUCAD train, NYU test and train; not used).
2. **Pass criterion**, written at 10:36 before any run: 654 samples; completion P, R, IoU and mIoU within 1.0 point of
   Table II; every class IoU within 2.0 points; own script within 0.1 point of `test.py`. The thresholds never changed;
   two dated notes on data layout and checkpoint names were added before any result was seen.
3. **Versions.** Python 2.7 and PyTorch 0.4.1 still install, and the CUDA 9.0 build works on a Quadro P3000 with driver 580.
   `torch_scatter` 1.1.2 does not compile (`torch/extension.h: No such file or directory`); 1.0.4 does. Its `setup.py` builds the CUDA
   part only if a GPU is visible, so that test is removed in the build stage. On the GPU `scatter_max` equals a plain loop.
   Python 3 was avoided on purpose: `_downsample_label` uses `/` as an integer division, so the ground truth would be wrong
   without an error message.
4. **Problem 1, import.** `ImportError: No module named sscMetrics`: the file is `SscMetrics.py`. The image has a link.
5. **Problem 2, data layout.** `test.py` lists `*.bin` and opens `.png` and `.npz`; the archive has only `<name>_voxels.npz`
   (preprocessed arrays), so it stops with `That was no valid data`. `docker/fetch_data.py` takes the `.bin` and `.png` files
   from the SSCNet archive (the origin named in the README) and the TSDF from the authors' archive.
   Check on all 654 samples: depth, labels (240x144x240 and 60x36x60) and the small TSDF computed from these files equal the authors' arrays; the
   pixel-to-voxel index differs in at most 0.002 % of the pixels of an image (6 of 307,200).
6. **Problem 3, checkpoint.** `load_state_dict` fails because every name starts with `module.` (saved from `DataParallel`).
   `docker/fetch_data.py` writes `PALNet_weights.pth.tar` with the same tensors and that prefix removed.
7. **Runs.** The README command (only paths changed) ran on every 27th image (25 images). The full set ran once through
   `docker/run_and_save.py`, which runs `test.py` unchanged and stores the predictions. On the 25 images both give the same numbers to
   the printed precision (class "tvs" is absent from those images; `test.py` prints 0 for it).
   The full run took 75 minutes (two CPUs, shared machine), nearly all of it in the data loader. That is over the planned limit of 59 minutes:
   the `timeout` signal was ignored by the container (hence `--init` in the usage). No sample was skipped.

## Result

Percent; NYUCAD, 654 images.

| | prec. | recall | IoU | ceil. | floor | wall | win. | chair | bed | sofa | table | tvs | furn. | objs. | mIoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper, Table II | 87.2 | 91.7 | 80.8 | 54.8 | 92.8 | 60.3 | 15.3 | 43.1 | 60.7 | 59.9 | 37.6 | 8.1 | 48.6 | 31.7 | 46.6 |
| `test.py` | 87.21 | 91.68 | 80.80 | 54.79 | 92.77 | 60.32 | 15.29 | 43.06 | 60.67 | 59.88 | 37.55 | 8.10 | 48.65 | 31.70 | 46.62 |
| Own script, same rules | 87.21 | 91.68 | 80.80 | 54.79 | 92.77 | 60.32 | 15.29 | 43.06 | 60.67 | 59.88 | 37.55 | 8.10 | 48.65 | 31.70 | 46.62 |
| Own script, SSCNet's rules and files | 86.70 | 91.76 | 80.40 | 41.76 | 95.17 | 58.52 | 13.32 | 42.00 | 60.27 | 59.29 | 36.40 | 6.61 | 50.97 | 26.96 | 44.66 |

```
[demo] ok  : 654 samples
[demo] ok  : completion and mIoU within 1.0 point of the paper
[demo] ok  : each class IoU within 2.0 points of the paper
[demo] ok  : own script within 0.1 point of test.py
[demo] RESULT: PASS
```

**Metrics compared with SSCNet's `evaluation_script.m`:**

- *Class IoU.* `SscMetrics.py` computes the IoU per image and averages over the images that contain the class, so false detections
  in images without the class do not count. SSCNet adds TP, FP and FN over the whole test set.
- *Completion.* `test.py` counts surface and occluded voxels; SSCNet counts only occluded ones. Both average per image.
- *Evaluated voxels.* The authors' TSDF selects a somewhat different set of voxels from SSCNet's `_vol_d4.mat` files (overlap 0.52 to 0.93
  in ten images checked). The labels are identical in those ten images (in all: 542 of 654).
- *Ignored label.* Surface voxels with label 255 (8 per image on average) are not ignored: they count as empty ground truth. The effect is
  0.02 points of mIoU.

The last table row uses SSCNet's own label and volume files with its rules. The completion numbers hardly change; the mIoU falls by 2.0 points, of which
1.8 come from the averaging rule (46.44 with per-image averaging on the same voxels). Table II quotes SSCNet's 40.0, which its authors' script
computes with the other rule. Which rule the other methods of the table used was not checked. The demo prints a similar row without
SSCNet's volume files ("SSCNet rules"), with completion on the occluded voxels of the authors' TSDF: IoU 74.86, mIoU 45.11.

## How to reproduce

The commands below use the first version of the image, which needs a GPU supported by CUDA 9.0. The version in this branch is started in the
same way and also runs on the CPU.

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/UniLauX__PALNet.git
cd UniLauX__PALNet
docker build -t palnet:demo .
mkdir -p data
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data" palnet:demo python docker/fetch_data.py /data
docker run --rm --init --gpus all --shm-size=2g -v "$PWD/data:/data:ro" palnet:demo
```

The README command, once the data are there:

```
docker run --rm --init --gpus all --shm-size=2g -v "$PWD/data:/data:ro" palnet:demo python ./test.py \
  --data_test=/data/NYUCADtest --batch_size=1 --workers=4 --resume=/data/PALNet_weights.pth.tar
```

The download needs about 1.7 GB of disk. The run used about 3.7 GB of GPU memory. More CPU cores shorten it: loading one sample takes
several seconds.

## Limitations / notes

- **Not tested, no weights or code released:** Table I (NYU), the PALNet-2D and PALNet-3D variants (Table III), the loss comparison (Table IV),
  SSCNet with the PA-Loss (Table V). The paper's main contribution, the PA-Loss, is a training loss. The repository has no loss function, only the per-voxel weights
  of the mode `TRAIN_GN` in `SscDataLoader.py` (comment: "use the size of the gradient as the weight of the loss").
- The speed in Table VI was not measured, because the machine was shared.
- The row "SSCNet's rules and files" was computed with a script outside the repository and SSCNet's `eval/NYUCADtest` files (300 MB), which the demo does not download.
- On a GPU, CUDA 9.0 supports cards up to the Volta generation. Tested on Pascal only. On newer cards, or without a GPU, the demo runs
  `test.py` on the CPU (see "Test of this branch"); this needs about 13 GB of memory.
- Review: all numbers of the `test.py` row were computed again from the saved predictions with separate code (identical to two decimals), and the final image gave the same numbers again on the 25 images.
- The full test set was run through the network once. The 25-image run repeats part of it with the same result.

## Test of this branch

Done on 2026-12-25 on a second computer with a fresh clone of this branch. Its GPU is an RTX 3090 (Ampere), which CUDA 9.0 does not support,
so **the network ran on the CPU there. The GPU results in this log come only from the first computer (Quadro P3000).**

- **Changes to the Docker files since the first replication:** `docker/device.py` is new. It asks the driver for the compute capability of the GPU,
  and up to 7.x the GPU is used as before. Otherwise it prints the reason and replaces the `.cuda()` calls, so that the unchanged `test.py` runs on
  the CPU. `DEVICE=gpu` stops with a message instead. `EVERY=27` selects 25 images. The PyTorch file is downloaded once instead of twice, because the
  first build here stopped with a network timeout.
- **All 654 images on the CPU** (2 cores, 3 h 39 min on a shared machine, 13 GB of memory at most): every number of `test.py` is equal to the GPU row
  above to two decimals, and all criteria are met (`RESULT: PASS`).
- **25 images on the CPU** (`EVERY=27`, 6.5 minutes): completion 87.97 / 93.03 / 82.30, mIoU 51.13, own script the same. The demo compares later
  runs of this subset with these values. They are not comparable with the paper.
- **Metrics, computed again with separate code** from the 654 saved CPU predictions: per image 46.62, summed over the test set 45.11; on SSCNet's label
  and volume files 46.44 and 44.66, completion 86.70 / 91.76 / 80.40. This agrees with the table above.
- **The same metric file is in the later repository** https://github.com/waterljwant/SSC of Jie Li, which also has DDRNet and AICNet. The
  README of VVNet says that its output is made for SSCNet's evaluation script. The paper only says that the IoU "is calculated for each category and
  then it is averaged over all the classes", which fits both rules.
- **Python 3:** with its rule for `/`, `_downsample_label` gives 0, 0 and 33 occupied voxels in three images instead of 6340, 6793 and 11669.
- **Data:** in 20 images, the depth, the labels, the pixel-to-voxel index and the TSDF made by `docker/fetch_data.py` equal the authors' arrays.
- **Checkpoint:** the released file loads directly if `test.py` removes `module.` from the names (222,960 parameters).
- **Not tested:** the GPU path was not run again after these changes. The check of the GPU generation was tested only with simulated values
  (6.1 and 7.0: GPU; 8.6: CPU, or a stop with `DEVICE=gpu`), because the RTX 3090 was in use by other work. The CPU runs above were started
  without `--gpus`.
