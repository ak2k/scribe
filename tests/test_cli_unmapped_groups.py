"""The group and ACL tests of test_cli.py where the user namespace does not map a group."""

from __future__ import annotations

import errno
import os
import struct
import sys
from typing import TYPE_CHECKING

import pytest

from tests import test_cli

if TYPE_CHECKING:
    from pathlib import Path

ACL_GROUP = 0x08  # the tag of an ACL entry that names a group


def test_the_group_and_acl_tests_do_not_fail_where_a_group_is_unmapped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The kernel answers EINVAL for a group the user namespace does not map.

    `os.chown` and `os.setxattr` give that answer here for every group but the
    process's own, so the test needs no namespace of its own.
    """
    own = os.getegid()
    other = own + 1
    named: list[int] = []
    chown = os.chown
    setxattr = getattr(os, "setxattr", None)  # Linux only

    def chown_mapped(path: Path, uid: int, gid: int) -> None:
        if gid not in (-1, own):
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        chown(path, uid, gid)

    def setxattr_mapped(path: Path, attribute: str, value: bytes) -> None:
        if attribute.startswith("system.posix_acl_"):
            entries = struct.iter_unpack("<HHI", value[4:])
            groups = [group for tag, _, group in entries if tag == ACL_GROUP]
            named.extend(groups)
            if any(group != own for group in groups):
                raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        assert setxattr is not None
        setxattr(path, attribute, value)

    monkeypatch.setattr(os, "getgroups", lambda: [own, other])
    monkeypatch.setattr(os, "chown", chown_mapped)
    monkeypatch.setattr(os, "setxattr", setxattr_mapped, raising=False)

    failed: list[str] = []
    for check in (
        test_cli.test_a_replaced_output_takes_no_acl_from_its_directory,
        test_cli.test_a_replaced_output_keeps_its_group,
    ):
        directory = tmp_path / check.__name__
        directory.mkdir()
        try:
            check(directory)
        except pytest.skip.Exception:
            pass
        except OSError as exc:
            failed.append(f"{check.__name__}: {exc}")

    assert failed == []
    # The ACL test needs no second group: it names the process's own and still runs.
    if sys.platform == "linux":
        assert named == [own]

    # A refusal other than EINVAL says nothing about the mapping, so it is not a skip.
    def chown_refused(path: Path, uid: int, gid: int) -> None:
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "chown", chown_refused)
    directory = tmp_path / "refused"
    directory.mkdir()
    refused: list[int | None] = []
    # A skip is caught too: let out, it would skip this test instead of failing it.
    try:
        test_cli.test_a_replaced_output_keeps_its_group(directory)
    except OSError as exc:
        refused.append(exc.errno)
    except pytest.skip.Exception:
        pass
    assert refused == [errno.EPERM]
