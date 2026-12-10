"""A zip is the transport encoding of an archive directory, and nothing else.

No bespoke staging: :func:`pack` zips what is on disk, so what the card
receives is what :func:`lib.result.ingest` wrote and the layout cannot drift
between the two. Whatever the card is to run with is put *into* the directory
first, by :func:`stage_harness`, rather than assembled on the way past.

What is left out is left out loudly. A subtree dropped by :func:`pack` has its
manifest entries rewritten to ``Failed`` inside the zip, so a package whose
deployment has been pruned fails by saying so rather than by a
``FileNotFoundError`` on a bitstream. The directory it was packed from is never
touched.

Like :mod:`lib.report` and :mod:`lib.archive`, and for the same reason, nothing
here imports FINN: this module is carried inside the archive it packs.
"""

import json
import os
import shutil
import zipfile

from .archive import FRAGMENT, Manifest, dump_manifest, read_manifest
from .board import backend_for
from .report import Failed

#: What a pruned subtree's artifacts say afterwards. The card is given the
#: deployment and sends back everything but; a second run against the archive
#: it returned has no bitstream to program, and should be told that rather than
#: discover it.
PRUNED = (
    "This archive does not contain deployment information "
    "as it already has deployment results."
)

#: ``lib/board_main.py`` is staged under this name, which is what makes the
#: archive runnable as ``python <name>.zip``.
MAIN = "__main__.py"

#: The FINN-free half of the harness. ``result``, ``config`` and ``steps``
#: import FINN and are deliberately absent: the machine holding the card has
#: none, and an archive that carried them would only fail later and further in.
HARNESS = (
    os.path.join("lib", "__init__.py"),
    os.path.join("lib", "archive.py"),
    os.path.join("lib", "board.py"),
    os.path.join("lib", "pack.py"),
    os.path.join("lib", "report.py"),
)

#: Build-machine diagnostics. Nothing on the card reads them and they are
#: megabytes of Vivado reports; no dead bytes, for the same reason as no dead
#: code.
NOT_PACKAGED = ("logs", "reports")

_SUITE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _copy(source: str, target: str) -> None:
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(source, target)


def stage_harness(root: str, board: str) -> list[str]:
    """Put what the card runs *inside* the archive. Returns what was staged.

    The archive becomes self-contained here and not in :func:`pack`, so the
    directory and the zip hold the same thing -- which is what lets a package
    be unpacked, looked at and re-zipped on a machine with no build host.

    One backend, not all three: a card is sent the runtime for the card it is.
    """
    backend = backend_for(board)
    if backend is None:
        raise ValueError("%s has no board backend: FINN's own shell flow is all of it" % board)

    staged = list(HARNESS) + ["/".join(backend.split(".")) + ".py"]
    for part in staged:
        _copy(os.path.join(_SUITE, part), os.path.join(root, part))
    _copy(os.path.join(_SUITE, "lib", "board_main.py"), os.path.join(root, MAIN))
    return staged + [MAIN]


def _under(path: str, excluded: tuple[str, ...]) -> bool:
    return any(path == part or path.startswith(part + "/") for part in excluded)


def _pruned(manifest: Manifest, excluded: tuple[str, ...]) -> Manifest:
    """One leg's declaration, as it reads once the excluded subtrees are gone."""
    return {
        artifact: Failed(PRUNED)
        if not isinstance(stage, Failed) and _under(stage.value, excluded)
        else stage
        for artifact, stage in manifest.items()
    }


def pack(root: str, out: str, exclude: tuple[str, ...] = ()) -> str:
    """Zip ``root`` into ``out``, minus ``exclude``. Returns ``out``.

    ``root`` is opened read-only. The pruned manifests are written into the
    zip and never back onto disk: the archive the card was given is still the
    archive the card was given afterwards, which is what makes a re-run a
    re-run rather than a second, different build.
    """
    excluded = tuple(part.rstrip("/") for part in exclude)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        for directory, children, files in os.walk(root):
            children.sort()
            where = os.path.relpath(directory, root)
            where = "" if where == "." else where.replace(os.sep, "/")
            children[:] = [
                child
                for child in children
                if child not in NOT_PACKAGED
                and not _under("/".join(filter(None, (where, child))), excluded)
            ]
            if where and not files and not children:
                # An empty directory is still something a leg declared and
                # something `resolve` stats. A zip holds no directories unless
                # it is told to, which would quietly turn one into an absence.
                package.writestr(where + "/", b"")
            for name in sorted(files):
                arcname = "/".join(filter(None, (where, name)))
                if _under(arcname, excluded):
                    continue
                if FRAGMENT.fullmatch(arcname):
                    package.writestr(
                        arcname,
                        json.dumps(
                            dump_manifest(
                                _pruned(read_manifest(os.path.join(directory, name)), excluded)
                            ),
                            indent=2,
                            sort_keys=True,
                        ),
                    )
                else:
                    package.write(os.path.join(directory, name), arcname)
    return out


def unpack(package: str, dest: str) -> str:
    """Extract ``package`` into ``dest``. Returns ``dest``.

    The caller names the directory: a zip has no opinion about where the
    archive it encodes should live, and two legs that disagreed about it would
    be reconstructing a path -- which is the thing the manifest exists to stop.
    """
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        archive.extractall(dest)
    return dest


def size(package: str) -> int:
    """What was written, in bytes. The card's rootfs is not a build host's."""
    return os.path.getsize(package)
