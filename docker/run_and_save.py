"""Run the authors' test.py unchanged and keep every prediction.

Usage: python docker/run_and_save.py <prediction dir> <arguments of test.py>

A wrapper around sscMetrics.get_score_completion stores the arrays that test.py
passes to it (before the function changes them). docker/device.py chooses between
the GPU and the CPU.
"""
import os
import runpy
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import device  # noqa: E402  (docker/device.py)
import sscMetrics  # noqa: E402  (needs the path above)


def main():
    device.select()
    out = sys.argv[1]
    original = sscMetrics.get_score_completion
    count = [0]

    def save_and_score(predict, target, nonempty=None):
        for sample in range(predict.shape[0]):
            np.savez_compressed(
                os.path.join(out, "{:04d}.npz".format(count[0])),
                label=np.argmax(predict[sample], axis=0).astype(np.uint8),
                target=target[sample].astype(np.uint8),
                nonempty=nonempty[sample] > 0)
            count[0] += 1
        return original(predict, target, nonempty)

    sscMetrics.get_score_completion = save_and_score
    script = os.path.join(ROOT, "test.py")
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
    print("saved {} predictions".format(count[0]))


if __name__ == "__main__":
    main()
