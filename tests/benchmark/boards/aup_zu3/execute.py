# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Program the AUP-ZU3 and run a batch through it.

The board half of the arrow, as :mod:`boards.kv260.execute` is for the KV260:
this is what the package's ``__main__.py`` reaches for, on the card and nowhere
else. The build host has no AUP-ZU3 in it, so nothing here is exercised by the
suite -- which is why every decision it makes lives in a pure function above
:func:`execute`, and :func:`execute` itself only opens the overlay, pushes the
frames and reads the counters back.

Identical to the KV260's but for the names: both cards are Zynq UltraScale+
MPSoCs driven by PYNQ over a ``.bit``, and the two overlays differ only inside
Vivado. A copy rather than a shared module, for the reason each board vendors
its own shell: a backend is what one card does, and the next card that is not
quite a KV260 would otherwise be a branch inside this one.

The card *is* the host here: PYNQ runs on the Zynq UltraScale+ APU, so unlike
the V80 there is no bus to name and no queue depth to check -- which is what
:class:`~lib.board.PynqHost` says by holding nothing.

``boards/aup_zu3`` is a namespace package on purpose: an ``__init__.py`` here
would be imported on the way to this module, and :mod:`boards.aup_zu3.build`
beside it imports FINN, which the card does not have.
"""

import numpy as np
import os
import sys

from lib.board import BatchSize, HostConfig
from lib.report import BoardResult, counted_cycles

#: The counter's instance name in the block design. PYNQ resolves an IP out of
#: the ``.hwh`` by name, so this is the whole of the handshake between
#: :mod:`boards.aup_zu3.build`, which creates the cell, and this module, which
#: drives it.
COUNTER = "perf_csr"

#: Its registers, in bytes: the V80's ``csr.sv`` map in 32-bit words. ``CTRL``
#: arms the run and reads back done, ``N_RUNS`` is the frames to measure,
#: ``PERF_LAT`` is the whole run and ``PERF_INT`` is the head of the interval
#: FIFO, popped by writing 1 to it.
CTRL = 0x00
N_RUNS = 0x04
PERF_LAT = 0x08
PERF_INT = 0x0C

#: What :func:`boards.aup_zu3.build.step_aup_zu3_hw_build` staged, and the shape
#: PYNQ wants: the PL bitstream, with the ``.hwh`` of the same stem beside it.
BITSTREAM = os.path.join("bitstreams", "finn-accel.bit")


def _intervals(counter, frames: BatchSize) -> list[int]:
    """Pop one per-frame interval per frame, as the shell pushed them.

    An empty FIFO reads back zero, and a zero-cycle frame is not a measurement:
    the counter saw fewer frame completions than the batch claimed, which means
    the beats-per-frame the shell was built with does not match the stream it
    is watching. Failing here names that, rather than handing
    :func:`~lib.report.counted_cycles` a steady state averaged over zeros.
    """
    popped = []
    for _ in range(frames):
        interval = counter.read(PERF_INT)
        if interval == 0:
            break
        popped.append(interval)
        counter.write(PERF_INT, 1)
    if len(popped) != frames:
        raise RuntimeError(
            "the counter recorded %d of %d frames: the shell's beats-per-frame "
            "does not match the output stream" % (len(popped), frames)
        )
    return popped


def execute(deployment: str, host: HostConfig, batch_size: BatchSize) -> BoardResult:
    """Open the overlay, run ``batch_size`` frames, and read the counters back."""
    python_dir = os.path.join(deployment, "python")
    # the generated driver imports its own neighbours by bare name
    sys.path.insert(0, python_dir)

    import driver
    from driver_base import FINNExampleOverlay

    accel = FINNExampleOverlay(
        bitfile_name=os.path.join(deployment, BITSTREAM),
        platform="pynq-iodma",
        io_shape_dict=driver.io_shape_dict,
        batch_size=batch_size,
        # The overlay's PL clock is fixed at build time by the shell
        # (PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ) and is what the counter ticks
        # to; 0 leaves it alone, where any other value would reclock the
        # measurement out from under the comparison against rtlsim.
        fclk_mhz=0,
        weight_dir=os.path.join(python_dir, "weights"),
    )
    if accel.num_outputs != 1:
        raise RuntimeError(
            "the counter watches one output stream, the design has %d" % accel.num_outputs
        )
    counter = getattr(accel, COUNTER)

    frames = np.load(os.path.join(deployment, "reference", "input.npy"))[:batch_size]
    for index in range(accel.num_inputs):
        folded = accel.fold_input(frames, ind=index)
        accel.copy_input_data_to_device(accel.pack_input(folded, ind=index), ind=index)

    # Armed here and not before the packing above: the counter is to bracket
    # the DMA launch and the run, which is the span rtlsim simulated. Packing
    # frames on the APU is not part of it.
    counter.write(N_RUNS, batch_size)
    counter.write(CTRL, 1)
    accel.execute_on_buffers()
    total = counter.read(PERF_LAT)
    intervals = _intervals(counter, batch_size)

    accel.copy_output_data_from_device(accel.obuf_packed[0])
    outputs = accel.unfold_output(accel.unpack_output(accel.obuf_packed[0]))
    return BoardResult(cycles=counted_cycles(total, intervals), outputs=tuple(outputs))
