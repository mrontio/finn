# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Where the archives go, and how a model directory gets imported.

This directory goes on ``sys.path`` so that each model's package -- and the
``lib`` it is built with -- import by bare name from wherever pytest was
started.
"""

import os
import sys

_BENCHMARK_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCHMARK_DIR not in sys.path:
    sys.path.insert(0, _BENCHMARK_DIR)

#: Where ``--archives`` is read from when it is not given on the command line.
#: A build is hours of synthesis and the archive is the only thing that
#: survives it, so the one knob that decides whether it outlives the session is
#: settable from the environment a CI job already has.
ARCHIVES_ENV = "BENCH_ARCHIVES"


def pytest_addoption(parser):
    parser.addoption(
        "--archives",
        default=os.environ.get(ARCHIVES_ENV),
        help=(
            "where to build each model's archive (default: $%s, or a temporary "
            "directory that dies with the session)" % ARCHIVES_ENV
        ),
    )
