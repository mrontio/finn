# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Which steps build a card's shell, keyed on the card.

:data:`lib.board.BACKENDS` is the other half of this: that one says which
module *drives* a card once it is programmed, this one says which steps
*program* it. Two tables rather than one because they are read on different
machines -- the card has no FINN and cannot import a build step, which is why
``BACKENDS`` names a module lazily and never touches this file.

A spec asks for its board's shell by injecting :func:`shell_steps` after
:attr:`lib.steps.Phase.GENERATE_OUTPUTS`. Nothing injects them on a spec's
behalf: FINN's own pipeline ends at a stitched IP and a driver, and whether a
build goes on to wrap those in an overlay is a property of the build, not of
the board it names. :func:`lib.result._deployed` reads the same distinction off
the directory a shell build stages into.

Imported lazily, for the same reason ``BACKENDS`` is: a module here pulls in
FINN and, for the V80, the CMake and Vivado plumbing behind its shell, which a
suite that only wanted the KV260's two steps should not pay for.
"""

import importlib

from lib.steps import Step

#: The module holding each card's build steps. A board absent from this table
#: has no shell of its own and its specs run FINN's stock flow to the end.
SHELLS = {
    "AUP-ZU3_8GB": "boards.aup_zu3.build",
    "KV260_SOM": "boards.kv260.build",
    "VCK190": "boards.vck190.build",
    "V80": "boards.v80.build",
}

#: What a shell build is made of, in the order it has to run. Not every board
#: has all three: only the V80 stages the reference I/O beside the stitched IP
#: as a step of its own, because its software build reads it from there rather
#: than copying it into the package at the end.
PARTS = ("STAGE_REFERENCE_IO", "HW_BUILD", "SW_BUILD")


def shell_steps(board: str) -> tuple[Step, ...]:
    """The steps that build ``board``'s shell, or none where it has none.

    An empty tuple and not a raise: a board with no shell is a board whose
    deployment FINN's own flow is the whole of, and a spec naming one has
    asked for something coherent. The hypotheses over the card are withdrawn
    for want of a deployment, which is what they are for.
    """
    module = SHELLS.get(board)
    if module is None:
        return ()
    built = importlib.import_module(module)
    return tuple(getattr(built, part) for part in PARTS if hasattr(built, part))
