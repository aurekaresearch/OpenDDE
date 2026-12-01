# pylint: disable=C0114
import os
from pathlib import Path


def default_root_dir() -> str:
    """Fallback OpenDDE root used when ``OPENDDE_ROOT_DIR`` is unset.

    Resolves to a standard per-user cache directory (``~/.cache/opendde``, honoring
    ``$XDG_CACHE_HOME``) regardless of install mode. This keeps runtime data out
    of the user's bare home directory and out of a read-only ``site-packages``
    for pip/wheel installs.
    """
    cache_home = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return str(Path(cache_home) / "opendde")
