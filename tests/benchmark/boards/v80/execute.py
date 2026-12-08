# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Program the V80 and run a batch through it.

The board half of the arrow: this is what the package's ``__main__.py`` reaches
for, on the machine holding the card and nowhere else. The build host has no
V80 in it, so nothing here is exercised by the suite -- which is why every
decision it makes lives in a pure function above :func:`execute`, and
:func:`execute` itself only opens the device, pushes the frames and reads the
counters back.

``boards/v80`` is a namespace package on purpose: an ``__init__.py`` here would
be imported on the way to this module, and the shell *build* steps it would
naturally hold import FINN, which the card does not have.
"""

import numpy as np
import os
import sys
from typing import Sequence

from lib.board import BatchSize, HostConfig
from lib.report import BoardResult, Cycles

def _cycles(total: int, intervals: Sequence[int]) -> Cycles:
    """The CSR counters as the same :class:`~lib.report.Cycles` the rest are read as.

    ``PERF_LAT_REG`` counts the whole run; ``PERF_INT_REG`` is a FIFO of
    per-frame intervals, popped once per frame. Everything after the first
    frame is pipeline-full, so the steady state is the mean of
    ``intervals[1:]`` -- the same quantity ``lib.result._simulation`` divides
    out of its span, and the inverse of ``_analytic``'s ``latency + (N-1) *
    steady``. What is left of the run once those are subtracted is the fill,
    which is the latency. One frame has no steady state to average over, so the
    single interval is both.
    """
    if not intervals:
        raise ValueError("the card returned no per-frame intervals")
    if len(intervals) == 1:
        return Cycles(total=total, latency=total, steady_state=intervals[0])
    tail = sum(intervals[1:])
    return Cycles(
        total=total,
        latency=total - tail,
        steady_state=round(tail / (len(intervals) - 1)),
    )


def _xfer_config(source: str, host: HostConfig) -> str:
    """``xfer_config.txt`` with the operator's bus substituted, and nothing else.

    The shell bakes the config's path in at compile time, pointing at the build
    machine's scratch, and the file it shipped names whichever card the shell
    was built beside. A package carried to another host re-points both rather
    than recreating the build tree there.
    """
    with open(source) as config:
        lines = config.read().splitlines()
    return (
        "\n".join(
            "pci_bus=%s" % host.pci_bus if line.startswith("pci_bus=") else line for line in lines
        )
        + "\n"
    )


def _queue_max(pci_bus: str) -> int:
    """How many queues the driver has been given for this card.

    Raising it is a root-only write to sysfs, so the package checks rather than
    attempts it: failing by name beats failing inside ``setup_qdma`` with an
    errno.
    """
    path = "/sys/bus/pci/devices/0000:%s:00.1/qdma/qmax" % pci_bus
    with open(path) as qmax:
        return int(qmax.read().strip())


_TORCH_DTYPE = {
    "INT8": "int8",
    "UINT8": "uint8",
    "INT16": "int16",
    "FP32": "float32",
    "FLOAT32": "float32",
}


def _as_tensor(array: np.ndarray, tag: str):
    """``array`` as the tensor the bindings declared they want for this port."""
    import torch

    want = np.dtype(_TORCH_DTYPE[tag.upper()])
    if array.dtype != want:
        array = array.view(want) if array.dtype.itemsize == want.itemsize else array.astype(want)
    return torch.from_numpy(np.ascontiguousarray(array))


def _weights(reference: str, runtime) -> list | None:
    """The per-core memory blocks the shell wants pushed before the first frame."""
    if runtime.FPGAOp.core_id_count() <= 0:
        return None
    return [
        _as_tensor(np.load(os.path.join(reference, "memblock_MVAU_rtl_id_%d.npy" % core)), tag)
        for core, tag in zip(runtime.FPGAOp.core_ids(), runtime.FPGAOp.core_dtypes())
    ]


def execute(deployment: str, host: HostConfig, batch_size: BatchSize) -> BoardResult:
    """Open the card, run ``batch_size`` frames, and read the counters back."""
    config = os.path.join(os.path.dirname(deployment), "xfer_config.txt")
    with open(config, "w") as out:
        out.write(_xfer_config(os.path.join(deployment, "config", "xfer_config.txt"), host))
    # the device is opened in the FPGAOp constructor, so both of these have to
    # be in place before v80_rt is imported, not before it is called
    os.environ["V80_XFER_CONFIG"] = config
    sys.path.insert(0, os.path.join(deployment, "python"))

    available = _queue_max(host.pci_bus)
    if available < host.queue_max:
        raise RuntimeError(
            "card %s has qmax %d, needs %d: run deployment/util/setup_queues.sh %s as root"
            % (host.pci_bus, available, host.queue_max, host.pci_bus)
        )

    import v80_rt

    reference = os.path.join(deployment, "reference")
    frames = _as_tensor(
        np.load(os.path.join(reference, "input.npy")), v80_rt.FPGAOp.in_dtype()
    )
    operator = v80_rt.FPGAOp(_weights(reference, v80_rt))
    if not operator.is_initialized():
        raise RuntimeError("the shell did not come up: see the [ERROR] lines above")

    outputs = operator.forward(batch_size, frames)
    latency, intervals = operator.perf()
    return BoardResult(
        cycles=_cycles(latency, intervals),
        outputs=tuple(outputs.detach().cpu().numpy()),
    )
