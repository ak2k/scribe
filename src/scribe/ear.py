"""Local recognizers' readings of clips of one recording, for a vote at the pick's spots.

Run through `uvx` and `ear_worker.py` rather than imported, as the diarizer is:
torch and transformers would join the project's own dependencies, which have to
build on every platform the flake targets.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, ValidationError

from scribe.diarizer import TOKEN_NAMES, Tools
from scribe.errors import EarError
from scribe.parakeet import TOKENLESS, child_env, run_in_own_group
from scribe.schema import FiniteFloat

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

PACKAGE = "transformers"
VERSION = "5.18.0"
# The measured environment's own pins; Cohere's feature extractor needs librosa.
WITH = ("torch==2.14.1", "numpy==2.5.3", "librosa==1.0.0")
PYTHON = "3.12"
# Dependencies as published by then: uvx otherwise resolves them afresh, and a
# dependency that moves can change the words. The measured environment resolved
# at about this time, after transformers 5.18.0 was published at 16:46Z.
EXCLUDE_NEWER = "2026-09-30T21:00:00Z"
# About 1 s per clip per recognizer on Apple silicon once cached. With downloads
# allowed a run can fetch only uv's packages and the small processor files:
# `resolve` refuses before any spawn unless both snapshots' weights are cached.
DEFAULT_TIMEOUT_S = 3600.0
# How the worker marks the one line that names its own failure.
FAILED = "scribe-ear: "
# What `resolve` finds in each pinned snapshot before anything is spawned.
_WEIGHTS = ("config.json", "model.safetensors")
_OFFLINE = {"UV_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
# uv's text when an offline resolution needs a package its cache lacks, as after a uv
# upgrade that starts a new index cache bucket.
_CACHE_MISS = "was not found in the cache"
# Heads uv's report of a failed resolution, which comes before any worker starts.
_UNSOLVED = "No solution found when resolving"
# EarError joins each whitespace run into one space; in the fill command, a run that is not
# a single space is written as $'\xHH' bytes, which bash and zsh read back unchanged.
_ALTERED = re.compile(r"\s{2,}|[^\S ]")
_RATE = "16000"
# The variables whose values are Hugging Face tokens.
_SECRETS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
# The token spellings the running public call has seen, at its start and in each child's
# environment, so a token the variables no longer hold is still taken out.
_SEEN: ContextVar[frozenset[str]] = ContextVar("_SEEN", default=frozenset())
# Kept from each end of a long report: uvx names the package first and ends with the cause.
_EXCERPT_CHARS = 150


@dataclass(frozen=True)
class Recognizer:
    """A local recognizer, pinned to the Hub snapshot the vote was measured with."""

    name: str
    model: str
    revision: str
    # Its worker alone is given the Hugging Face token; no other child needs it.
    gated: bool


RECOGNIZERS = (
    Recognizer(
        "cohere-transcribe",
        "CohereLabs/cohere-transcribe-03-2026",
        "b1eacc2686a3d08ceaae5f24a88b1d519620bc09",
        gated=True,
    ),
    Recognizer(
        "qwen3-asr",
        "Qwen/Qwen3-ASR-1.7B-hf",
        "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        gated=False,
    ),
)


# Extra fields are refused: the worker ships with this module, so a field it
# writes and this does not read is a mismatch between the two.
class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    versions: dict[str, str]
    device: str
    dtype: str
    runtime_s: FiniteFloat
    texts: list[str]


@dataclass(frozen=True)
class Heard:
    """One recognizer's text for each clip, and what it ran on."""

    recognizer: Recognizer
    versions: dict[str, str]
    device: str
    dtype: str
    runtime_s: float
    texts: tuple[str, ...]


def parse_output(recognizer: Recognizer, raw: bytes, clips: int) -> Heard:
    """Read `recognizer`'s worker's OUT file, which must hold one text for each of `clips`.

    Raises:
        EarError: `raw` is not the worker's shape, or holds another number of texts.

    """
    try:
        parsed = _Output.model_validate_json(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise EarError(
            f"{recognizer.name} wrote an unexpected answer: {first['msg']} "
            f"(at {where or 'top level'})"
        ) from exc
    if len(parsed.texts) != clips:
        raise EarError(f"{recognizer.name} heard {len(parsed.texts)} of {clips} clips")
    return Heard(
        recognizer,
        parsed.versions,
        parsed.device,
        parsed.dtype,
        parsed.runtime_s,
        tuple(parsed.texts),
    )


def _host() -> tuple[str, str]:
    return platform.system(), platform.machine()


def _expanded(setting: str) -> str:
    # As Hugging Face's client expands a cache setting, which leaves a `~user`
    # with no home as written; Path.expanduser would raise on it.
    return os.path.expandvars(os.path.expanduser(setting))  # noqa: PTH111  # Path's form raises


def _hub_cache() -> Path:
    # Hugging Face's own lookup order and expansion, so this is the cache its client would read.
    home = os.getenv("HF_HOME", str(Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"))
    hub = os.getenv(
        "HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", str(Path(_expanded(home)) / "hub"))
    )
    return Path(_expanded(hub))


def _excerpt(completed: subprocess.CompletedProcess[str]) -> str:
    # The worker's own line names the cause; warnings and progress bars would bury it.
    own = [line for line in completed.stderr.splitlines() if line.startswith(FAILED)]
    if own:
        return f": {own[-1].removeprefix(FAILED)}"
    shown = completed.stderr if completed.stderr.strip() else completed.stdout
    # Redacted before the cut, which could leave a token's halves on its two sides.
    excerpt = _redacted(" ".join(shown.split()))
    if len(excerpt) > 2 * _EXCERPT_CHARS:
        excerpt = f"{excerpt[:_EXCERPT_CHARS]} ... {excerpt[-_EXCERPT_CHARS:]}"
    return f": {excerpt}" if excerpt else ""


def _spellings(env: Mapping[str, str]) -> set[str]:
    # As _Gemini._redact does for its key. HF_TOKEN_PATH names a file, so it is left as written.
    # Each token as the variable holds it and as Hugging Face reads it (line breaks dropped, ends
    # stripped); a value Hugging Face reads as empty holds none. Each is also spelled as Python
    # escapes it, as an OSError writes the path it names, and with every whitespace run joined
    # into one space, as EarError writes a message.
    forms: set[str] = set()
    for value in (env.get(name, "") for name in _SECRETS):
        read = re.sub(r"[\r\n]", "", value).strip()
        if read:
            forms |= {value, read}
    forms |= {repr(form)[1:-1] for form in forms}
    return forms | {" ".join(form.split()) for form in forms}


def _redacted(message: str) -> str:
    # The longer spelling goes first, so a spelling that holds another is not left in part.
    forms = sorted(_SEEN.get() | _spellings(os.environ), key=lambda form: (-len(form), form))

    def marked(marker: str) -> str:
        text = message
        for form in forms:
            text = text.replace(form, marker)
        return text

    text = marked("[redacted]")
    if any(form in text for form in forms):
        # The marker, alone or with what is beside it, spells a token; a character that no
        # spelling holds cannot.
        free = (chr(code) for code in itertools.count(ord("*")))
        text = marked(next(char for char in free if not any(char in form for form in forms)))
    return text


def _without_secrets[**P, R](call: Callable[P, R]) -> Callable[P, R]:
    # Every EarError a public method raises is rebuilt with the token values taken out, since
    # uvx's resolved path and the worker's report can both hold one.
    @functools.wraps(call)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        seen = _SEEN.set(_SEEN.get() | _spellings(os.environ))
        try:
            return call(*args, **kwargs)
        except EarError as exc:
            # `from None`: the chained cause (an OSError naming the path) would show the value.
            raise EarError(_redacted(str(exc))) from None
        finally:
            _SEEN.reset(seen)

    return guarded


def _escaped(run: re.Match[str]) -> str:
    # shlex quotes every word holding whitespace, so the run is closed out of those quotes.
    return "'$'" + "".join(f"\\x{byte:02x}" for byte in run.group().encode()) + "''"


class LocalEars:
    """Readings by each of RECOGNIZERS on this machine, nothing uploaded."""

    def __init__(
        self,
        run: Callable[..., subprocess.CompletedProcess[str]] = run_in_own_group,
        *,
        which: Callable[[str], str | None] | None = None,
        host: Callable[[], tuple[str, str]] = _host,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        """Hold the run settings; nothing is probed or spawned until called.

        Args:
            run: Process runner for ffmpeg and uvx, injectable so tests never spawn anything.
            which: PATH lookup. Default: `shutil.which`.
            host: Operating system and machine names, as `platform` reports them.
            timeout_s: Ceiling for the decode and for each worker.

        """
        self._run = run
        self._which = which
        self._host = host
        self.timeout_s = timeout_s

    @_without_secrets
    def resolve(self, recognizers: Sequence[Recognizer] = RECOGNIZERS, /) -> Tools:
        """Check this machine can run each of `recognizers`, spawning nothing.

        Args:
            recognizers: Which of RECOGNIZERS to check for.

        Raises:
            EarError: this is not macOS on arm64, `uvx` or ffmpeg is not on PATH,
                or a pinned snapshot is not in the Hugging Face cache or cannot be read.

        """
        system, machine = self._host()
        # Only Apple silicon's GPU was measured; elsewhere the words are untested.
        if (system, machine) != ("Darwin", "arm64"):
            raise EarError(
                f"the recognizers need Apple silicon (macOS on arm64); this is {system} {machine}"
            )
        # Resolved at call time, so a patched `shutil.which` is used.
        which = self._which or shutil.which
        uvx, ffmpeg = which("uvx"), which("ffmpeg")
        if uvx is None:
            raise EarError("uvx is not on PATH; the recognizers run through it")
        if ffmpeg is None:
            raise EarError("ffmpeg is not on PATH; the recognizers read the audio with it")
        hub = _hub_cache()
        for spec in recognizers:
            snapshot = (
                hub / f"models--{spec.model.replace('/', '--')}" / "snapshots" / spec.revision
            )
            for name in _WEIGHTS:
                try:
                    cached = (snapshot / name).is_file()
                except OSError as exc:
                    raise EarError(
                        f"cannot look for {spec.model} at {spec.revision} in the Hugging Face "
                        f"cache: {exc}"
                    ) from exc
                if not cached:
                    raise EarError(
                        f"{spec.model} at {spec.revision} is not in the Hugging Face cache: "
                        f"no {name} under {snapshot}"
                    )
        return Tools(uvx, ffmpeg)

    def _spawn(
        self, argv: list[str], what: str, env: dict[str, str], fill: list[str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        # The child can report the token it is handed; the public call's guard resets this.
        _SEEN.set(_SEEN.get() | _spellings(env))
        try:
            completed = self._run(argv, env=env, timeout=self.timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise EarError(f"{what} did not finish within {self.timeout_s:g} s") from exc
        except OSError as exc:
            raise EarError(f"cannot run {argv[0]}: {exc}") from exc
        if completed.returncode != 0:
            # A worker's report can hold the phrase too; only uv's report has it after the heading.
            if fill and _CACHE_MISS in completed.stderr.partition(_UNSOLVED)[2]:
                # Nothing is fetched here: the operator fills the cache once, then reruns.
                unset = "UV_OFFLINE unset"
                # UV_NO_CACHE gives each run a temporary cache, which no fill outlasts.
                if "UV_NO_CACHE" in env:
                    unset += "; UV_NO_CACHE unset for this and every later run"
                raise EarError(
                    f"{what} exited {completed.returncode}: uv's cache lacks a package this "
                    f"offline run needs; fill it once with downloads allowed ({unset}): "
                    # Redacted before quoting, which spells a token's whitespace as escapes.
                    f"{_ALTERED.sub(_escaped, shlex.join(map(_redacted, fill)))}"
                )
            raise EarError(f"{what} exited {completed.returncode}{_excerpt(completed)}")
        return completed

    @_without_secrets
    def hear(
        self,
        audio: Path,
        clips: Sequence[tuple[float, float]],
        *,
        max_new_tokens: int = 256,
        offline: bool = True,
        recognizers: Sequence[Recognizer] = RECOGNIZERS,
    ) -> tuple[Heard, ...]:
        """Transcribe each of `clips` of `audio`, in seconds, by each of `recognizers` in turn.

        Args:
            audio: The recording.
            clips: Start and end of each stretch, each transcribed on its own.
            max_new_tokens: Ceiling on the tokens each recognizer writes for one clip.
            offline: Use only what uv and Hugging Face have cached; download nothing.
            recognizers: Which of RECOGNIZERS run, so a caller can tell one's failure
                from another's.

        Raises:
            EarError: `resolve` failed, a working file could not be written, or the
                decode or a worker failed, timed out, or left no readable answer.

        """
        tools = self.resolve(recognizers)
        try:
            # Raises when the working directory is gone and `audio` is relative.
            source = str(audio.absolute())
        except OSError as exc:
            raise EarError(f"cannot find {audio}: {exc}") from exc
        try:
            # A directory left behind costs disk; failing on it would discard an answer in hand.
            scratch = tempfile.TemporaryDirectory(prefix="scribe-ear-", ignore_cleanup_errors=True)
        except OSError as exc:
            raise EarError(f"cannot make a working directory: {exc}") from exc
        with scratch as workdir:
            samples = Path(workdir) / "audio.f32"
            # Float samples, not the diarizer's 16-bit wav: the vote was measured on these.
            decode = [tools.ffmpeg, "-nostdin", "-v", "error", "-i", source, "-vn"]
            decode += ["-ac", "1", "-ar", _RATE, "-f", "f32le", str(samples)]
            self._spawn(decode, "ffmpeg", child_env(*TOKENLESS))
            return tuple(
                self._worker(tools.uvx, spec, samples, clips, max_new_tokens, offline=offline)
                for spec in recognizers
            )

    def _worker(
        self,
        uvx: str,
        spec: Recognizer,
        samples: Path,
        clips: Sequence[tuple[float, float]],
        max_new_tokens: int,
        *,
        offline: bool,
    ) -> Heard:
        path, out = samples.with_name(f"{spec.name}.json"), samples.with_name(f"{spec.name}.out")
        request = {
            "audio": str(samples),
            "name": spec.name,
            "model": spec.model,
            "revision": spec.revision,
            "intervals": [list(clip) for clip in clips],
            "max_new_tokens": max_new_tokens,
        }
        try:
            path.write_text(json.dumps(request), encoding="utf-8")
        except OSError as exc:
            raise EarError(f"cannot write {spec.name}'s request: {exc}") from exc
        env = child_env(*(TOKEN_NAMES if spec.gated else TOKENLESS))
        # The cache `resolve` checked: a variable its setting names may not be passed on.
        env["HF_HUB_CACHE"] = str(_hub_cache())
        if offline:
            env.update(_OFFLINE)
        pins = [uvx, "--python", PYTHON, "--exclude-newer", EXCLUDE_NEWER]
        pins += ["--from", f"{PACKAGE}=={VERSION}"]
        pins += [option for pin in WITH for option in ("--with", pin)]
        with resources.as_file(resources.files("scribe") / "ear_worker.py") as worker:
            # -P keeps the worker's own directory, which holds scribe's modules, off its path.
            argv = [*pins, "python", "-P", str(worker), str(path), str(out)]
            fill = [*pins, "python", "-c", "pass"]
            completed = self._spawn(argv, spec.name, env, fill)
        try:
            raw = out.read_bytes()
        except OSError:
            raw = b""
        if not raw:
            raise EarError(f"{spec.name} exited 0 without writing an answer{_excerpt(completed)}")
        return parse_output(spec, raw, len(clips))
