"""Choose where the network runs: on the GPU, or on the CPU when the GPU cannot be used.

PyTorch 0.4.1 for CUDA 9.0 has kernels up to the Volta generation (compute
capability 7.x). On newer cards (RTX 30 series and later, 8.x and up) CUDA 9.0
is not supported, so nothing is started there.

DEVICE=auto (default) uses the GPU if it is supported and the CPU otherwise,
DEVICE=cpu always uses the CPU, DEVICE=gpu stops if there is no supported GPU.
"""
from __future__ import print_function

import ctypes
import os
import sys

import torch

NEWEST_MAJOR = 7


def compute_capability():
    """(major, minor) of the first GPU, or None. Asks the driver only: no CUDA context is made."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if driver.cuInit(0) != 0 or driver.cuDeviceGet(ctypes.byref(device), 0) != 0:
        return None
    # 75 and 76: CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR
    for value, attribute in ((major, 75), (minor, 76)):
        if driver.cuDeviceGetAttribute(ctypes.byref(value), attribute, device) != 0:
            return None
    return major.value, minor.value


def use_cpu():
    """Let the unchanged test.py run without a GPU: its .cuda() calls leave the data where they are."""
    load = torch.load
    torch.cuda.is_available = lambda: True  # test.py stops otherwise
    torch.cuda.device_count = lambda: 0
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    torch.load = lambda path: load(path, map_location="cpu")
    # test.py does not switch the gradients off, which costs several GB here
    torch.set_grad_enabled(False)


def select():
    wanted = os.environ.get("DEVICE", "auto")
    if wanted not in ("auto", "cpu", "gpu"):
        sys.exit("[demo] DEVICE must be auto, cpu or gpu")
    if wanted == "cpu":
        reason = "DEVICE=cpu"
    else:
        capability = compute_capability()
        if capability is None:
            reason = "no GPU found"
        elif capability[0] > NEWEST_MAJOR:
            reason = "this GPU (compute capability {}.{}) is too new for CUDA 9.0".format(*capability)
        else:
            print("[demo] the network runs on the GPU (compute capability {}.{})".format(*capability))
            return "gpu"
        if wanted == "gpu":
            sys.exit("[demo] stopped: " + reason)
    print("[demo] the network runs on the CPU: " + reason)
    print("[demo] (the line 'Great, You have 0 CUDA device!' of test.py can be ignored)")
    use_cpu()
    return "cpu"
