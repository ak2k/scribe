"""What scribe asks of the operating system for its own process, before a command runs."""

from __future__ import annotations

import ctypes
import sys
from contextlib import suppress

# macOS's <sys/resource.h>.
_IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES = 3
_IOPOL_SCOPE_PROCESS = 0
_IOPOL_MATERIALIZE_DATALESS_FILES_ON = 2


def materialize_dataless_files() -> None:
    """Have macOS fetch an online-only file when this process reads it.

    launchd starts its processes with this off, and their children inherit that, so a
    scribe run from pueue or a LaunchAgent fails with EDEADLK on an online-only Drive
    file. Where the call cannot be made, such a read still fails that way.
    """
    if sys.platform != "darwin":
        return
    with suppress(AttributeError, OSError):
        setiopolicy = ctypes.CDLL(None).setiopolicy_np
        setiopolicy.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int)
        setiopolicy.restype = ctypes.c_int
        setiopolicy(
            _IOPOL_TYPE_VFS_MATERIALIZE_DATALESS_FILES,
            _IOPOL_SCOPE_PROCESS,
            _IOPOL_MATERIALIZE_DATALESS_FILES_ON,
        )
