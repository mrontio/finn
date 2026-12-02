# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The benchmark harness, split by the part of the type specification -- the
Haskell in ``CLAUDE.md`` -- that each module carries.

``config`` is a model's input specification, ``steps`` the pipeline it may
deviate from, ``result`` what a finished build is worth, and ``util`` the
helpers a model directory reaches for. ``benchmark.py``, one level up, is the
``benchmark :: BenchmarkSpec -> IO BenchmarkResult`` that joins them.

Nothing is re-exported here on purpose: a model directory names the module it
takes each thing from.
"""
