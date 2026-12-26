"""Second computation of the PALNet metrics, and comparison with the paper.

Usage: python docker/evaluate.py <NYUCADtest dir> <prediction dir> <output of test.py>

Only the predicted labels come from the network run. The ground truth and the
evaluated voxels are computed here from the .bin and .npz files, without the
code of SscDataLoader.py and SscMetrics.py. The variable EVERY tells how many
images docker/run_demo.sh has selected.
"""
from __future__ import division, print_function

import glob
import os
import re
import sys

import numpy as np

CLASSES = ["ceil.", "floor", "wall", "win.", "chair", "bed", "sofa", "table", "tvs", "furn.", "objs."]
# Table II of the paper, row PALNet (NYUCAD), in percent
PAPER_SC = [87.2, 91.7, 80.8]
PAPER_SSC = [54.8, 92.8, 60.3, 15.3, 43.1, 60.7, 59.9, 37.6, 8.1, 48.6, 31.7]
PAPER_MIOU = 46.6
SAMPLES = 654
# prec., recall, IoU and mIoU that we got for EVERY=27 (25 images, on a CPU)
OURS_27 = [87.97, 93.03, 82.30, 51.13]
# SSCNet: 36 NYU classes to the 11 classes of the benchmark
MAP = np.array([0, 1, 2, 3, 4, 11, 5, 6, 7, 8, 8, 10, 10, 10, 11, 11, 9, 8, 11, 11, 11,
                11, 11, 11, 11, 11, 11, 10, 10, 11, 8, 10, 11, 9, 11, 11, 11])
HEADER_BYTES = 19 * 4  # voxel origin (3 floats) and camera pose (16 floats)


def blocks(volume):
    """(240, 144, 240) to (60, 36, 60, 64): the 4x4x4 voxels of each output voxel."""
    split = volume.reshape(60, 4, 36, 4, 60, 4)
    return split.transpose(0, 2, 4, 1, 3, 5).reshape(60, 36, 60, 64)


def ground_truth(bin_file):
    with open(bin_file, "rb") as stream:
        stream.seek(HEADER_BYTES)
        runs = np.frombuffer(stream.read(), dtype=np.uint32).reshape(-1, 2)
    lookup = np.full(256, 255, dtype=np.uint8)
    lookup[:len(MAP)] = MAP
    fine = blocks(np.repeat(lookup[runs[:, 0]], runs[:, 1]).reshape(240, 144, 240))
    counts = np.stack([(fine == label).sum(axis=3) for label in range(12)], axis=3)
    ignored = (fine == 255).sum(axis=3)
    free = counts[..., 0] + ignored > 0.95 * 64
    label = counts[..., 1:].argmax(axis=3) + 1
    label[free] = np.where(counts[..., 0] > ignored, 0, 255)[free]
    return label


def ratio(top, bottom):
    return top / bottom if bottom else 0.0


def completion(gt, pred):
    tp = np.sum((gt > 0) & (pred > 0))
    fp = np.sum((gt == 0) & (pred > 0))
    fn = np.sum((gt > 0) & (pred == 0))
    return [ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tp, tp + fp + fn)]


def class_counts(gt, pred):
    table = np.bincount(12 * gt + pred, minlength=144).reshape(12, 12)
    tp = np.diag(table)
    return np.stack([tp, table.sum(axis=0) - tp, table.sum(axis=1) - tp])[:, 1:]


def per_image_iou(counts):
    """Mean over the images that contain the class (test.py); 0 if no image does."""
    tp, fp, fn = counts[:, 0], counts[:, 1], counts[:, 2]
    present = tp + fn > 0
    iou = np.where(present, tp / np.maximum(tp + fp + fn, 1), 0)
    return 100 * iou.sum(axis=0) / np.maximum(present.sum(axis=0), 1)


def pooled_iou(counts):
    """TP, FP and FN added over the whole test set (SSCNet)."""
    tp, fp, fn = counts.sum(axis=0)
    return np.where(tp + fn > 0, 100 * tp / np.maximum(tp + fp + fn, 1), 0)


def class_mean(values, counts):
    """Mean over the classes that occur in the images (all 11 in the full test set)."""
    return values.sum() / np.count_nonzero(counts[:, 0].sum(axis=0) + counts[:, 2].sum(axis=0))


def row(name, values):
    print("{:<34}".format(name) + "".join("{:7.2f}".format(v) for v in values))


def read_test_output(path):
    with open(path) as stream:
        text = stream.read()
    first = re.search(r"Results of completion\] p ([\d.]+), r ([\d.]+), IoU ([\d.]+)", text)
    second = re.search(r"mIoU ([\d.]+), SSC IoU:\[([^\]]*)\]", text)
    if not first or not second:
        sys.exit("[demo] RESULT: FAIL (test.py printed no result)")
    return (100 * np.array([float(v) for v in first.groups()]),
            100 * np.array([float(v) for v in second.group(2).split()])[1:],
            100 * float(second.group(1)))


def main():
    data, predictions, output = sys.argv[1:4]
    truth_files = sorted(glob.glob(os.path.join(data, "*.bin")))
    saved_files = sorted(glob.glob(os.path.join(predictions, "*.npz")))
    names = ["test", "ignore", "occluded"]
    sc = {name: [] for name in names}
    ssc = {name: [] for name in names}
    differing = 0
    for truth_file, saved_file in zip(truth_files, saved_files):
        with np.load(saved_file) as saved:
            pred = saved["label"].T.astype(np.int64)
            their_target, their_mask = saved["target"].T, saved["nonempty"].T
        gt = ground_truth(truth_file)
        with np.load(truth_file[:-4] + ".npz") as arrays:
            tsdf = blocks(arrays["tsdf"])
        surface = (tsdf == 1).sum(axis=3) > 2
        not_free = ((tsdf <= 0) | (tsdf == 1)).any(axis=3)
        known = gt != 255
        # test.py keeps surface voxels even where the label is 255 ("ignore")
        mask = (not_free & known) | surface
        differing += int(np.any(gt != their_target) or np.any(mask != their_mask))
        clean = np.where(known, gt, 0)

        # As test.py: for completion 255 counts as empty in both volumes; for the
        # classes only the ground truth is set to empty, the prediction stays.
        sc["test"].append(completion(clean[mask], np.where(known, pred, 0)[mask]))
        ssc["test"].append(class_counts(clean[mask], pred[mask]))
        for name, region in (("ignore", not_free & known), ("occluded", not_free & known & ~surface)):
            sc[name].append(completion(gt[region], pred[region]))
            ssc[name].append(class_counts(gt[region], pred[region]))

    sc = {name: 100 * np.mean(values, axis=0) for name, values in sc.items()}
    ssc = {name: np.array(values) for name, values in ssc.items()}
    count = min(len(truth_files), len(saved_files))
    printed_sc, printed_ssc, printed_miou = read_test_output(output)
    own_ssc = per_image_iou(ssc["test"])
    own_miou = class_mean(own_ssc, ssc["test"])
    every = int(os.environ.get("EVERY", "1"))
    expected = (SAMPLES + every - 1) // every

    print("\n{} samples; ground truth or evaluated voxels differ from the loader in {}".format(count, differing))
    print(" " * 34 + "".join("{:>7}".format(c) for c in ["prec.", "recall", "IoU"] + CLASSES + ["mIoU"]))
    row("paper, Table II (654 images)", PAPER_SC + PAPER_SSC + [PAPER_MIOU])
    row("test.py", list(printed_sc) + list(printed_ssc) + [printed_miou])
    row("own script, same rules", list(sc["test"]) + list(own_ssc) + [own_miou])
    values = per_image_iou(ssc["ignore"])
    row("own, label 255 always ignored", list(sc["ignore"]) + list(values) + [class_mean(values, ssc["ignore"])])
    values = pooled_iou(ssc["test"])
    row("own, SSCNet rules (*)", list(sc["occluded"]) + list(values) + [class_mean(values, ssc["test"])])
    values = pooled_iou(ssc["ignore"])
    row("own, SSCNet rules, 255 ignored", list(sc["occluded"]) + list(values) + [class_mean(values, ssc["ignore"])])
    print("(*) completion on occluded voxels only; class IoU with TP, FP and FN added over all images")

    checks = [("{} samples".format(expected), len(truth_files) == len(saved_files) == expected)]
    if every == 1:
        checks += [
            ("completion and mIoU within 1.0 point of the paper",
             np.max(np.abs(printed_sc - PAPER_SC)) <= 1.0 and abs(printed_miou - PAPER_MIOU) <= 1.0),
            ("each class IoU within 2.0 points of the paper", np.max(np.abs(printed_ssc - PAPER_SSC)) <= 2.0)]
    else:
        print("[demo] note: only {} of the {} images, so the paper's row is not a criterion".format(count, SAMPLES))
    if every == 27:
        checks += [("completion and mIoU within 0.1 point of our own values for these images",
                    np.max(np.abs(np.append(printed_sc, printed_miou) - OURS_27)) <= 0.1)]
    checks += [
        ("own script within 0.1 point of test.py",
         bool(np.all(np.abs(np.concatenate([sc["test"] - printed_sc, own_ssc - printed_ssc,
                                            [own_miou - printed_miou]])) <= 0.1)))]
    for text, passed in checks:
        print("[demo] {}: {}".format("ok  " if passed else "FAIL", text))
    passed = all(result for _, result in checks)
    print("[demo] RESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
