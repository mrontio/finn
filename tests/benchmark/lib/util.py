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
    if datatype.is_integer():
        frames = rng.integers(datatype.min(), datatype.max() + 1, (count,) + tuple(shape))
    else:
        # float inputs are normalised images far more often than not
        frames = rng.uniform(0.0, 1.0, (count,) + tuple(shape))
    return frames.astype(np.float32)
