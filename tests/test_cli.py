from __future__ import annotations

import errno
import json
import os
import resource
import shutil
import signal
import stat
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.core import TyperGroup, TyperOption
from typer.main import get_command
from typer.testing import CliRunner

from scribe.cli import app, terms_app, voices_app
from scribe.schema import Engine, Source, Transcript, Word
from scribe.turns import turns_from_speakers
from scribe.writers import to_markdown

FIXTURES = Path(__file__).parent / "fixtures"
runner = CliRunner()


def _staged(tmp_path: Path, name: str = "transcript_two_speakers.json") -> Path:
    staged = tmp_path / name
    shutil.copy(FIXTURES / name, staged)
    return staged


def _written(tmp_path: Path, *runs: tuple[int, str]) -> Path:
    """Write a transcript whose words, one per second, come in (speaker, "words") runs."""
    said = [(speaker, text) for speaker, line in runs for text in line.split()]
    words = [
        Word(text=text, start=float(index), end=index + 0.9, speaker=speaker)
        for index, (speaker, text) in enumerate(said)
    ]
    staged = tmp_path / "inline.json"
    Transcript(
        source=Source(kind="audio", ref="inline.mp3"),
        engine=Engine(name="xai-stt"),
        text=" ".join(text for _, text in said),
        words=words,
    ).dump(staged)
    return staged


def test_turns_writes_json_and_markdown_by_default(tmp_path: Path) -> None:
    staged = _staged(tmp_path)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged)])

    assert result.exit_code == 0, result.output
    written = sorted(p.name for p in tmp_path.iterdir())
    assert written == [
        "transcript_two_speakers.json",
        "transcript_two_speakers.md",
        "transcript_two_speakers.turns.json",
    ]
    reloaded = Transcript.load(tmp_path / "transcript_two_speakers.turns.json")
    # Both one-word replies follow a sentence end, so each keeps its own turn.
    assert len(reloaded.turns) == 7
    assert reloaded.words == Transcript.load(staged).words


def test_turns_honors_out_dir_and_repeated_format(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    out = tmp_path / "artifacts"

    result = runner.invoke(
        app,
        [
            "turns",
            "--no-llm-speakers",
            str(staged),
            "--out-dir",
            str(out),
            "--format",
            "srt",
            "--format",
            "vtt",
        ],
    )

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == [
        "transcript_two_speakers.srt",
        "transcript_two_speakers.vtt",
    ]
    assert (out / "transcript_two_speakers.vtt").read_text(encoding="utf-8").startswith("WEBVTT")


def test_turns_thresholds_reach_the_stage(tmp_path: Path) -> None:
    # A one-word flicker mid-sentence: a micro-turn at the defaults, merged away.
    staged = _written(tmp_path, (7, "so the plan"), (4, "is"), (7, "set for now"))

    merged = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--stdout"])
    kept = runner.invoke(
        app,
        [
            "turns",
            "--no-llm-speakers",
            str(staged),
            "--stdout",
            "--min-turn-words",
            "1",
            "--min-turn-seconds",
            "0",
        ],
    )

    assert merged.exit_code == 0, merged.output
    assert merged.stdout.count("**Speaker") == 1
    assert kept.exit_code == 0, kept.output
    assert kept.stdout.count("**Speaker") == 3


def test_turns_snap_words_reaches_the_stage(tmp_path: Path) -> None:
    staged = _written(tmp_path, (7, "we are done. and so"), (4, "the next item is here"))

    snapped = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--stdout"])
    unsnapped = runner.invoke(
        app, ["turns", "--no-llm-speakers", str(staged), "--stdout", "--snap-words", "0"]
    )

    assert snapped.exit_code == 0, snapped.output
    assert "we are done.\n" in snapped.stdout
    assert unsnapped.exit_code == 0, unsnapped.output
    assert "we are done. and so\n" in unsnapped.stdout


def test_a_negative_snap_words_exits_two(tmp_path: Path) -> None:
    staged = _staged(tmp_path)

    result = runner.invoke(app, ["turns", str(staged), "--stdout", "--snap-words", "-1"])

    assert result.exit_code == 2
    assert result.stdout == ""


def test_stdout_prints_markdown_and_writes_nothing(tmp_path: Path) -> None:
    staged = _staged(tmp_path)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--stdout"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("**Speaker 1** [00:00:00]\n")
    assert [p.name for p in tmp_path.iterdir()] == ["transcript_two_speakers.json"]


def test_a_transcript_with_turns_but_no_words_keeps_its_turns(tmp_path: Path) -> None:
    # The shape an imported meeting arrives in: speaker turns, no word timings.
    staged = _staged(tmp_path, "transcript_numbers.turns.json")
    original = Transcript.load(staged)
    out = tmp_path / "artifacts"

    result = runner.invoke(
        app, ["turns", str(staged), "--out-dir", str(out), "--format", "json", "--format", "srt"]
    )
    printed = runner.invoke(app, ["turns", str(staged), "--stdout"])

    assert result.exit_code == 0, result.output
    assert Transcript.load(out / "transcript_numbers.turns.turns.json").turns == original.turns
    assert "Speaker 2: Sure. The total came to $1,234.56" in (
        out / "transcript_numbers.turns.srt"
    ).read_text(encoding="utf-8")
    assert printed.exit_code == 0, printed.output
    assert printed.stdout.count("**Speaker") == len(original.turns)


def test_a_transcript_with_neither_words_nor_turns_exits_two(tmp_path: Path) -> None:
    staged = _staged(tmp_path, "transcript_numbers.turns.json")
    Transcript.load(staged).model_copy(update={"turns": []}).dump(staged)

    result = runner.invoke(app, ["turns", str(staged)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert len(result.stderr.strip().splitlines()) == 1
    assert list(tmp_path.iterdir()) == [staged]


def test_missing_input_exits_two_without_a_traceback(tmp_path: Path) -> None:
    result = runner.invoke(app, ["turns", str(tmp_path / "absent.json")])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_malformed_input_exits_two_without_a_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"text": "no source here"}', encoding="utf-8")

    result = runner.invoke(app, ["turns", str(bad)])

    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1
    assert list(tmp_path.iterdir()) == [bad]


def test_a_non_finite_time_exits_two_with_one_stderr_line(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    raw = staged.read_text(encoding="utf-8")
    staged.write_text(raw.replace('"start": 0.2,', '"start": Infinity,', 1), encoding="utf-8")

    result = runner.invoke(app, ["turns", str(staged)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert len(result.stderr.strip().splitlines()) == 1
    assert list(tmp_path.iterdir()) == [staged]


def test_a_non_utf8_input_exits_two_without_a_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "not-utf8.json"
    bad.write_bytes(b"\xff\xfe")

    result = runner.invoke(app, ["turns", str(bad)])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_a_raw_api_payload_is_not_a_transcript(tmp_path: Path) -> None:
    staged = _staged(tmp_path, "xai_diarized_two_speakers.json")

    result = runner.invoke(app, ["turns", str(staged), "--stdout"])

    assert result.exit_code == 2
    assert "Traceback" not in result.output


def test_an_unwritable_out_dir_exits_two_without_a_traceback(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("a regular file where a directory must go", encoding="utf-8")

    result = runner.invoke(app, ["turns", str(staged), "--out-dir", str(blocker)])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1


def test_an_out_dir_below_a_regular_file_exits_two_without_a_traceback(tmp_path: Path) -> None:
    # The plan counts a missing --out-dir as one to create, so the mkdir is
    # what refuses this one.
    staged = _staged(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("a regular file where a directory must go", encoding="utf-8")

    result = runner.invoke(
        app, ["turns", "--no-llm-speakers", str(staged), "--out-dir", str(blocker / "sub")]
    )

    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert len(result.output.strip().splitlines()) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blocker", staged.name]


def test_a_write_that_fails_partway_leaves_the_previous_output_whole(tmp_path: Path) -> None:
    # A full disk: the write stops after a prefix. call-sweep counts an output
    # newer than its recording as done, so a truncated file must never land.
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert markdown.read_text(encoding="utf-8") == "previous\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [staged.name, markdown.name]


def test_a_write_that_fails_partway_leaves_each_other_format_whole(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        for extension, suffix in (("json", ".turns.json"), ("srt", ".srt"), ("vtt", ".vtt")):
            out = tmp_path / extension
            out.mkdir()
            previous = out / f"transcript_two_speakers{suffix}"
            previous.write_text("previous\n", encoding="utf-8")
            resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
            try:
                result = runner.invoke(
                    app,
                    [
                        "turns",
                        "--no-llm-speakers",
                        str(staged),
                        "--out-dir",
                        str(out),
                        "--format",
                        extension,
                    ],
                )
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
            assert result.exit_code == 2, result.output
            assert previous.read_text(encoding="utf-8") == "previous\n", extension
            assert [p.name for p in out.iterdir()] == [previous.name], extension
    finally:
        signal.signal(signal.SIGXFSZ, handler)


def test_a_linked_output_is_written_through_its_link(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    target = store / "notes.md"
    target.write_text("previous\n", encoding="utf-8")
    link = tmp_path / "transcript_two_speakers.md"
    link.symlink_to(target)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 0, result.output
    assert link.is_symlink()
    assert "Speaker 1" in target.read_text(encoding="utf-8")
    assert [p.name for p in store.iterdir()] == [target.name]


def test_an_output_name_near_the_length_limit_is_written_whole(tmp_path: Path) -> None:
    # A 241-byte stem keeps "<stem>.speakers.json" within 255 bytes, and makes
    # the json output's name 252: no room for a temporary sibling that adds to it.
    staged = _staged(tmp_path).rename(tmp_path / f"{'m' * 241}.json")
    output = tmp_path / f"{'m' * 241}.turns.json"
    output.write_text("previous\n", encoding="utf-8")
    command = ["turns", "--no-llm-speakers", str(staged), "--format", "json"]
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        cut = runner.invoke(app, command)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert cut.exit_code == 2, cut.output
    assert output.read_text(encoding="utf-8") == "previous\n"

    written = runner.invoke(app, command)

    assert written.exit_code == 0, written.output
    Transcript.model_validate_json(output.read_text(encoding="utf-8"))
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([staged.name, output.name])


@pytest.mark.parametrize("mode", [0o644, 0o444], ids=["writable", "read-only"])
def test_a_file_at_the_temporary_name_is_left_alone(tmp_path: Path, mode: int) -> None:
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    # The name the writer tries first: a file already there is not this run's.
    occupant = tmp_path / f".{markdown.name}.{os.getpid()}.tmp"
    occupant.write_text("unrelated\n", encoding="utf-8")
    occupant.chmod(mode)
    command = ["turns", "--no-llm-speakers", str(staged), "--format", "md"]
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        cut = runner.invoke(app, command)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)

    assert cut.exit_code == 2, cut.output
    assert markdown.read_text(encoding="utf-8") == "previous\n"

    written = runner.invoke(app, command)

    assert written.exit_code == 0, written.output
    assert "Speaker 1" in markdown.read_text(encoding="utf-8")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [staged.name, markdown.name, occupant.name]
    )
    assert occupant.read_text(encoding="utf-8") == "unrelated\n"


def test_a_link_through_a_missing_directory_exits_two(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    link = tmp_path / "transcript_two_speakers.md"
    # The kernel cannot pass through the missing "retired", so no write goes through the link.
    link.symlink_to(Path("retired", "..", "notes.md"))

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == [staged.name, link.name]


def test_a_private_output_is_never_staged_where_others_can_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    markdown.chmod(0o600)
    # A sibling's mode as its final one is applied, when it already holds the whole text.
    modes: list[int] = []
    chmod = Path.chmod

    def spy(self: Path, mode: int, *, follow_symlinks: bool = True) -> None:
        modes.append(stat.S_IMODE(self.stat().st_mode))
        chmod(self, mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", spy)
    umask = os.umask(0o022)
    try:
        result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])
    finally:
        os.umask(umask)

    assert result.exit_code == 0, result.output
    assert modes
    assert all(mode & ~0o600 == 0 for mode in modes), [oct(mode) for mode in modes]
    assert stat.S_IMODE(markdown.stat().st_mode) == 0o600


def test_a_fifo_output_stays_a_fifo_and_its_reader_gets_the_markdown(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    fifo = tmp_path / "transcript_two_speakers.md"
    os.mkfifo(fifo)
    # Held open across the run, so the text written waits in the pipe for it.
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])
        received = os.read(reader, 1 << 16)
    finally:
        os.close(reader)

    assert result.exit_code == 0, result.output
    assert stat.S_ISFIFO(fifo.stat().st_mode)
    assert "Speaker 1" in received.decode()


def test_turns_holds_a_fifo_output_open_from_its_proof_to_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path)
    fifo = tmp_path / "transcript_two_speakers.md"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    between: list[object] = []
    built = turns_from_speakers

    def watched(*args: Any, **kwargs: Any) -> Any:
        # After the writability proof, before the write: a reader waiting on
        # the FIFO reads end of file if no writer holds it open here.
        try:
            between.append(os.read(reader, 1 << 16))
        except BlockingIOError:
            between.append(BlockingIOError)
        return built(*args, **kwargs)

    monkeypatch.setattr("scribe.cli.turns_from_speakers", watched)
    # The held descriptor takes the text: a write by name would open the FIFO again.
    named: list[Path] = []

    def spy(path: Path, text: str) -> None:
        named.append(path)

    monkeypatch.setattr("scribe.cli._write_artifact", spy)
    try:
        result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])
        received = os.read(reader, 1 << 16)
    finally:
        os.close(reader)

    assert between == [BlockingIOError]
    assert named == []
    assert result.exit_code == 0, result.output
    assert "Speaker 1" in received.decode()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_a_cut_short_rewrite_in_a_read_only_dir_leaves_the_output_as_it_was(
    tmp_path: Path,
) -> None:
    staged = _staged(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    markdown = out / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    before = markdown.stat()
    out.chmod(0o555)
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, hard))
    try:
        result = runner.invoke(
            app,
            ["turns", "--no-llm-speakers", str(staged), "--out-dir", str(out), "--format", "md"],
        )
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, handler)
        out.chmod(0o755)

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert markdown.read_text(encoding="utf-8") == "previous\n"
    # call-sweep counts an output newer than its recording as done.
    assert markdown.stat().st_mtime_ns == before.st_mtime_ns


def test_a_replaced_output_keeps_the_acl_that_shuts_its_group_out(tmp_path: Path) -> None:
    if sys.platform != "linux":
        pytest.skip("POSIX ACLs are set here through Linux extended attributes")
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    # user::rw- group::--- mask::r-- other::---: the mode reads 0o640, as the
    # group bits show the mask, yet the owning group reads nothing.
    unset = 0xFFFFFFFF
    entries = ((0x01, 0o6), (0x04, 0), (0x10, 0o4), (0x20, 0))
    acl = struct.pack("<I", 2) + b"".join(
        struct.pack("<HHI", tag, permissions, unset) for tag, permissions in entries
    )
    try:
        os.setxattr(markdown, "system.posix_acl_access", acl)
    except OSError as exc:
        if exc.errno != errno.ENOTSUP:
            raise
        pytest.skip("this file system keeps no POSIX ACLs")

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 0, result.output
    assert "Speaker 1" in markdown.read_text(encoding="utf-8")
    assert "system.posix_acl_access" in os.listxattr(markdown)
    assert os.getxattr(markdown, "system.posix_acl_access") == acl
    assert sorted(p.name for p in tmp_path.iterdir()) == [staged.name, markdown.name]


def test_a_replaced_output_takes_no_acl_from_its_directory(tmp_path: Path) -> None:
    if sys.platform != "linux":
        pytest.skip("POSIX ACLs are set here through Linux extended attributes")
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    markdown.chmod(0o640)
    # A new file here inherits a read entry by name, which the output never had.
    # The group named is this process's own, so no other group has to be mapped here.
    unset = 0xFFFFFFFF
    entries = (
        (0x01, 0o7, unset),
        (0x04, 0o5, unset),
        (0x08, 0o4, os.getegid()),
        (0x10, 0o5, unset),
    )
    entries += ((0x20, 0, unset),)
    default = struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)
    try:
        os.setxattr(tmp_path, "system.posix_acl_default", default)
    except OSError as exc:
        if exc.errno != errno.ENOTSUP:
            raise
        pytest.skip("this file system keeps no POSIX ACLs")

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 0, result.output
    assert "Speaker 1" in markdown.read_text(encoding="utf-8")
    assert "system.posix_acl_access" not in os.listxattr(markdown)
    assert stat.S_IMODE(markdown.stat().st_mode) == 0o640


def test_a_replaced_output_keeps_its_group(tmp_path: Path) -> None:
    others = [group for group in os.getgroups() if group != os.getegid()]
    if not others:
        pytest.skip("this user is in no group but its own")
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")
    # A file of this user's own group in its place would open it to that group.
    try:
        os.chown(markdown, -1, others[0])
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        pytest.skip("this user namespace does not map the group")
    markdown.chmod(0o640)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 0, result.output
    assert "Speaker 1" in markdown.read_text(encoding="utf-8")
    assert markdown.stat().st_gid == others[0]
    assert stat.S_IMODE(markdown.stat().st_mode) == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == [staged.name, markdown.name]


@pytest.mark.parametrize("body", ["notes.md/", "notes.md/.", "hop/"])
def test_a_link_that_names_a_directory_is_not_written_as_a_file(tmp_path: Path, body: str) -> None:
    staged = _staged(tmp_path)
    (tmp_path / "hop").symlink_to("notes.md")
    link = tmp_path / "transcript_two_speakers.md"
    # The kernel reads a trailing "/" or "." as a directory, which a file written there is not.
    link.symlink_to(body)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([staged.name, "hop", link.name])


def test_an_output_forty_links_away_is_written_through_them(tmp_path: Path) -> None:
    if sys.platform != "linux":
        pytest.skip("macOS follows at most 32 links in one lookup")
    staged = _staged(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    target = store / "notes.md"
    target.write_text("previous\n", encoding="utf-8")
    # Linux follows 40 links in one lookup: the chain and the output's own link.
    reached = target
    for index in range(39):
        link = store / f"link{index}"
        link.symlink_to(reached)
        reached = link
    (tmp_path / "transcript_two_speakers.md").symlink_to(reached)

    result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])

    assert result.exit_code == 0, result.output
    assert "Speaker 1" in target.read_text(encoding="utf-8")
    assert (tmp_path / "transcript_two_speakers.md").is_symlink()


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes through any mode bits")
def test_an_output_made_read_only_after_the_check_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged(tmp_path)
    markdown = tmp_path / "transcript_two_speakers.md"
    markdown.write_text("previous\n", encoding="utf-8")

    def protect(built: Transcript) -> str:
        # The speaker passes take minutes after the pre-check, time enough to protect the file.
        markdown.chmod(0o444)
        return to_markdown(built)

    monkeypatch.setattr("scribe.cli.to_markdown", protect)
    try:
        result = runner.invoke(app, ["turns", "--no-llm-speakers", str(staged), "--format", "md"])
    finally:
        markdown.chmod(0o644)

    assert result.exit_code == 2, result.output
    assert "cannot write artifacts" in result.stderr
    assert markdown.read_text(encoding="utf-8") == "previous\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [staged.name, markdown.name]


def test_a_read_only_out_dir_exits_two_without_a_traceback(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    out = tmp_path / "read-only"
    out.mkdir()
    out.chmod(0o555)

    try:
        result = runner.invoke(
            app, ["turns", "--no-llm-speakers", str(staged), "--out-dir", str(out)]
        )
    finally:
        out.chmod(0o755)

    assert result.exit_code == 2
    assert "cannot write artifacts" in result.stderr
    assert result.exception is None or isinstance(result.exception, SystemExit)


def test_an_input_that_is_its_own_output_is_refused_before_any_write(tmp_path: Path) -> None:
    # The json artifact is written first; a check made per artifact would
    # already have written it by the time the markdown turned out to be the input.
    staged = tmp_path / "x.md"
    shutil.copy(FIXTURES / "transcript_two_speakers.json", staged)

    result = runner.invoke(app, ["turns", str(staged), "--format", "json", "--format", "md"])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert len(result.stderr.strip().splitlines()) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["x.md"]
    assert staged.read_bytes() == (FIXTURES / "transcript_two_speakers.json").read_bytes()


@pytest.mark.parametrize(
    ("link", "target"), [("t.md", "t.json"), ("t.srt", "t.md")], ids=["input", "other-output"]
)
def test_a_hard_linked_output_is_refused_before_any_write(
    tmp_path: Path, link: str, target: str
) -> None:
    _staged(tmp_path).rename(tmp_path / "t.json")
    (tmp_path / "t.md").write_text("earlier output\n", encoding="utf-8")
    (tmp_path / link).unlink(missing_ok=True)
    (tmp_path / link).hardlink_to(tmp_path / target)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    result = runner.invoke(
        app, ["turns", str(tmp_path / "t.json"), "--format", "md", "--format", "srt"]
    )

    assert result.exit_code == 2
    assert len(result.stderr.strip().splitlines()) == 1
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_a_refused_out_dir_is_not_created(tmp_path: Path) -> None:
    # `new/..` names the input's own directory, so the markdown would be the
    # input; creating `new` first would leave it behind after the refusal.
    staged = tmp_path / "x.md"
    shutil.copy(FIXTURES / "transcript_two_speakers.json", staged)

    result = runner.invoke(app, ["turns", str(staged), "--out-dir", str(tmp_path / "new" / "..")])

    assert result.exit_code == 2
    assert [p.name for p in tmp_path.iterdir()] == ["x.md"]


def test_a_case_only_out_dir_through_a_missing_directory_is_refused(tmp_path: Path) -> None:
    # The planned markdown does not exist until `new` is created, so only
    # comparing it after resolving `new/..` sees that it names the input.
    work = tmp_path / "work"
    work.mkdir()
    if not (tmp_path / "WORK").exists():
        pytest.skip("the volume is case-sensitive")
    staged = work / "x.md"
    shutil.copy(FIXTURES / "transcript_two_speakers.json", staged)

    result = runner.invoke(
        app,
        [
            "turns",
            str(staged),
            "--out-dir",
            str(tmp_path / "WORK" / "new" / ".."),
            "--format",
            "md",
        ],
    )

    assert result.exit_code == 2
    assert [p.name for p in work.iterdir()] == ["x.md"]
    assert staged.read_bytes() == (FIXTURES / "transcript_two_speakers.json").read_bytes()


def test_schema_prints_parseable_json() -> None:
    result = runner.invoke(app, ["schema"])

    assert result.exit_code == 0, result.output
    printed: object = json.loads(result.stdout)
    assert printed == Transcript.model_json_schema()
    assert '"title": "Transcript"' in result.stdout


def test_help_at_60_columns_shows_every_option_name_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("typer.rich_utils.MAX_WIDTH", 60)
    group = get_command(app)
    assert isinstance(group, TyperGroup)
    cut: list[str] = []
    for name, command in sorted(group.commands.items()):
        shown = runner.invoke(app, [name, "--help"]).stdout
        names = [
            option
            for param in command.params
            if isinstance(param, TyperOption) and not param.hidden
            for option in (*param.opts, *param.secondary_opts)
            if option.startswith("--")
        ]
        cut += [f"{name} {option}" for option in names if option not in shown]
    assert cut == []


def test_terms_help_is_plain_like_the_top_level_help() -> None:
    # `scribe terms` is built with the top-level app's mode; terms_app holds the same one so
    # the group built on its own prints the same plain help.
    assert app.rich_markup_mode is None
    assert terms_app.rich_markup_mode is None
    assert voices_app.rich_markup_mode is None
