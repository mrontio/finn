# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The helpers a model directory reaches for: paths, budgets, verification frames."""

import numpy as np
import os

from .config import N_INPUTS, Config, VerificationInput


def suite_dir(*parts: str) -> str:
    """A path under ``tests/benchmark/``, wherever FINN is checked out."""
    return os.path.join(os.environ["FINN_ROOT"], "tests", "benchmark", *parts)


def target_cycles(config: Config) -> float:
    """The per-frame cycle budget ``target_fps`` asks for, at the device clock."""
    return 1.0e9 / (config.device.clock_period_ns * config.target_fps)


def uniform_frames(shape, datatype, seed: int = 0, count: int = N_INPUTS) -> VerificationInput:
    """``count`` uniformly random frames of ``shape``, within ``datatype``.

    ``shape`` is one frame, without the batch dimension. Fix the seed and these
    are a constant, so two runs of a model are comparable.
    """
    rng = np.random.default_rng(seed)
    size = (count,) + tuple(shape)
    if datatype.is_integer():
        low, high = int(datatype.min()), int(datatype.max())
        # A datatype's range is not its set of values: BIPOLAR runs from -1 to 1
        # and holds no zero. Draw from what the datatype allows where that is
        # narrower than its range; enumerating is only worth it when short.
        span = np.arange(low, high + 1) if high - low < 256 else None
        allowed = None if span is None else span[datatype.allowed(span)]
        if allowed is not None and len(allowed) < len(span):
            frames = rng.choice(allowed, size)
        else:
            frames = rng.integers(low, high + 1, size)
    else:
        # float inputs are normalised images far more often than not
        frames = rng.uniform(0.0, 1.0, size)
    return frames.astype(np.float32)
