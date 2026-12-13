"""The voice library's setting: which folder holds it, and whether `scribe voices` is on."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from scribe.errors import InputValidationError

if TYPE_CHECKING:
    from collections.abc import Mapping

# DIVERGE: an environment variable, not config.Settings: Settings reads .env with
# extra="forbid" and nothing but its own test constructs it; scribe's other per-host
# settings (SCRIBE_PARAKEET_*) are environment variables read where they are used.
LIBRARY_SETTING = "SCRIBE_VOICES_DIR"


def library_dir(environ: Mapping[str, str]) -> Path:
    """Return the voice library's folder.

    Raises:
        InputValidationError: The setting is unset or empty, is not an absolute path,
            or names no folder.
    """
    value = environ.get(LIBRARY_SETTING, "")
    if not value:
        raise InputValidationError(
            f"{LIBRARY_SETTING} is not set; it names the voice library's folder, "
            "and `scribe voices` is off without it"
        )
    path = Path(value)
    if not path.is_absolute():
        raise InputValidationError(f"{LIBRARY_SETTING} must be an absolute path, not {value}")
    try:
        is_folder = path.is_dir()
    except OSError:
        # is_dir re-raises a stat error other than a missing path (EACCES, ENAMETOOLONG);
        # a folder scribe cannot stat is no library either.
        is_folder = False
    if not is_folder:
        raise InputValidationError(f"{LIBRARY_SETTING} names {value}, which is not a folder")
    return path


def configured(environ: Mapping[str, str]) -> Path | None:
    """Return the voice library's folder, or None when the setting is unset or empty."""
    if not environ.get(LIBRARY_SETTING, ""):
        return None
    return library_dir(environ)
