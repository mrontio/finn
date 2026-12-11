# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What the card is, and how the machine holding it is told which one.

The zip itself is :mod:`lib.pack`'s business -- a zip is the transport encoding
of an archive directory and nothing more. What is left here is the half that is
about the *card*: which backend drives it, and what that backend has to be told
about how it is attached.

The card measures and does not judge: :func:`run_board` returns a
:class:`~lib.report.BoardResult` and nothing more, because every hypothesis is
a claim about an archive holding all four result sets and :mod:`lib.judge`
reaches them back at the repo.

Like :mod:`lib.report`, and for the same reason, nothing here imports FINN.
"""

import importlib
import os
from dataclasses import dataclass

from .archive import DEPLOYMENT_DIR, FACTS_PATH, read_facts
from .report import BoardResult

# --- the two machines ------------------------------------------------------


@dataclass(frozen=True)
class Deployment:
    """Where a board backend's build step left its artifacts, and whose they are.

    One directory rather than the five paths the type specification names: the
    layout inside it is fixed and :func:`lib.result._deployment` checks it, so
    there is nothing for a caller to get wrong by passing the pieces apart.
    """

    name: str
    board: str
    directory: str
    clock_period_ns: float


@dataclass(frozen=True)
class V80Host:
    """Which card, and how deep its queue."""

    pci_bus: str  # "e2", as the shell's xfer_config.txt has it
    queue_max: int


@dataclass(frozen=True)
class PynqHost:
    """Nothing: on a Versal the card *is* the host.

    PYNQ runs on the device's own APU and resolves the overlay out of the
    ``.hwh`` beside the PDI, so there is no bus to name and no queue to size.
    An empty constructor rather than reusing :class:`V80Host` with ignored
    fields -- a package carried to a VCK190 has nothing to get wrong.
    """


#: What the machine holding the card has to be told about it. A sum, because
#: the two cards are attached differently and neither one's answer is a
#: degenerate case of the other's.
HostConfig = V80Host | PynqHost

BatchSize = int


#: The boards whose shell flow is their own, and the module that drives each
#: one's card.
#: A module rather than a record of functions: ``execute`` is the only member
#: anything on the card calls, and naming it lazily is what keeps the build
#: steps -- which import FINN -- out of the package.
BACKENDS = {
    "V80": "boards.v80.execute",
    "VCK190": "boards.vck190.execute",
    "KV260_SOM": "boards.kv260.execute",
    "AUP-ZU3_8GB": "boards.aup_zu3.execute",
}


def backend_for(board: str) -> str | None:
    """``None`` where FINN's own shell flow is the whole story."""
    return BACKENDS.get(board)


# --- what the card does with it --------------------------------------------


def _board(root: str) -> str:
    """Which card this archive was built for, off its facts.

    ``facts.json`` and not a second file written beside it: the board is one of
    the things that is neither estimate nor measurement, and a package that
    stated it twice could state it two ways.
    """
    return read_facts(os.path.join(root, FACTS_PATH)).board


def host_for(root: str, pci_bus: str, queue_max: int) -> HostConfig:
    """The host configuration this archive's backend expects.

    Read off the archive rather than asked for on the command line: whoever
    carries a zip to a card should not have to know which of the two kinds of
    attachment it was built for, and the V80 arguments are meaningless to a
    VCK190, whose PYNQ runtime runs on the card's own APU.
    """
    return V80Host(pci_bus=pci_bus, queue_max=queue_max) if _board(root) == "V80" else PynqHost()


def run_board(root: str, host: HostConfig, batch_size: BatchSize, backend=None) -> BoardResult:
    """Run the extracted archive on the card and return what it measured.

    No verdict: every hypothesis is a claim about an archive holding all four
    result sets, and the card holds one of them. :mod:`lib.judge` reaches them
    back at the repo, which is also what keeps one set of tolerances over a run.

    ``root`` is the *extracted* archive, not the zip: ``v80_rt`` is a C
    extension and ``zipimport`` will not load one out of an archive.

    ``backend`` is the seam a machine with no card drives this through, and the
    real path takes it too -- a card is not a mode, it is the default argument.
    """
    if backend is None:
        backend = importlib.import_module(backend_for(_board(root)))
    return backend.execute(os.path.join(root, DEPLOYMENT_DIR), host, batch_size)
