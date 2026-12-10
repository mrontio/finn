# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A time series over the archives the benchmark suite already judges.

Looser than the suite proper: this package reads a populated ``history/`` tree
(see ``plotting.history``) and plots what it finds. It writes nothing back
into an archive and asserts no hypothesis of its own -- ``lib.judge`` still
owns that -- it only reads the same verdicts and result sets across commits
instead of one archive at a time.
"""
