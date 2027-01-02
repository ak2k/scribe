# scribe

A command line tool that turns an audio file into a diarized, cleaned
transcript. Each stage is a subcommand reading and writing one JSON schema, so
a run can be resumed, re-run, or inspected at any point. Planned, not yet
built: Krisp meetings as an input, and a quality evaluation of the output.

## Transcribe an audio file

```bash
export XAI_API_KEY=...             # required; never logged or written into an artifact
scribe transcribe talk.wav         # writes talk.transcript.json beside the input
scribe turns talk.transcript.json  # renders the speaker turns as markdown
```

On macOS every `scribe` command first turns on materialization of dataless
files for its own process, so a `scribe` that launchd started (a pueue task, a
LaunchAgent) can read an online-only Google Drive file and does not fail with
`Resource deadlock avoided`.

Batch transcription costs $0.10 per audio hour. `--out` picks the path,
`--language ""` drops number formatting, `--no-diarize` drops speaker ids.
`--vad-threshold` sets xAI's voice-activity gate from 0 to 1; the default, 0,
turns it off, because the API's own default of 0.5 skipped long stretches of
clear speech. Without `--vote`, a write that fails
partway (a full disk) leaves a regular `--out` file as it was.

`--vote` adds two engines, Parakeet TDT v3 run locally and Gemini, and changes
or adds a word of xAI's only where both agree. Three or more words added in a
row inside a pause of 2 s or more in xAI's words get no speaker (`turns` labels
them `Speaker ?`), since xAI may have dropped another speaker's turn there.
`--out` holds the voted transcript, and each engine's own goes beside it
(`talk.parakeet.json`, `talk.xai.json`, `talk.gemini.json`). A run that fails
after writing one of them removes an earlier run's `--out`, so it does not sit
beside files it was not voted from. It needs local
Parakeet (below), `ffmpeg` and `GEMINI_API_KEY` as well, sends the audio to
Google too, and adds about $0.55 per audio hour, capped by `--max-usd`
(default $3).

Parakeet TDT v3 runs locally and uploads nothing. On Apple silicon it runs
through `uvx` as `parakeet-mlx`, about 45 s per audio hour, and a first run
downloads a ~1.2 GB model. Elsewhere, Linux included, it runs as whisper.cpp's
`parakeet-cli`, found on `PATH` or at `SCRIBE_PARAKEET_CLI`, on the ggml model
file `SCRIBE_PARAKEET_MODEL` names by absolute path (scribe downloads nothing;
the host provides both), with `ffmpeg` on `PATH` to convert the audio. That
takes 6 to 28 min per audio hour on 8 CPU threads, by the machine's load, and
more per hour under 11 min of audio (5 min of audio took 1.5 to 5 min).
`SCRIBE_PARAKEET_THREADS` sets the count, at most 8 unless set.
`parakeet-cli` holds all the audio it is given in memory, about 15 GB for 31 min,
and heard no words in an hour of audio, so audio over 31 min goes to it in
overlapping pieces of about 30 min, one at a time. Audio it could not finish
within the run's limit at its slow pace, about 2.1 h with the 60-min limit, less
the conversion's time and the same again for the cuts, is refused before it
runs, and the cross-check checks that audio by loudness
instead. A host measured faster or slower sets its own slow pace in
`SCRIBE_PARAKEET_PACE`, in minutes per audio hour; at 12, the 60-min limit
holds about 5 h. `scribe parakeet AUDIO` runs it alone.

xAI can drop a passage of speech and return no words for it. So `transcribe`
then cross-checks its words against Parakeet. Parakeet's transcript goes
beside `--out` (`talk.parakeet.json`). Where xAI's words leave a hole of 2 s or
more in which Parakeet heard at least 3 words xAI has nowhere near, those
words are inserted without a speaker (`turns` labels them `Speaker ?`), and
each filled span is printed; a stretch where Parakeet hears many words that no
hole can take is printed as possible dropped speech, to listen to. Where
Parakeet cannot run, or hears no words where xAI heard some, the holes are
checked by loudness, as `scribe gaps` does.
The cross-check never changes the exit code, and a failure in it keeps xAI's
transcript. With `--vote` the voted words are filled the same way.
`--no-cross-check` skips it. Without `--vote`, so does an `--out` that exists
and is not a regular file (`/dev/null`, a FIFO), with one line on stderr.
`scribe fill TRANSCRIPT REFERENCE` runs the fill
on transcripts already written; it exits 2 when the two record different audio
(their `source.sha256` differ). `scribe pick TRANSCRIPT REFERENCE` has a model
pick, at each spot where the two disagree, which of their two readings was
said, from the conversation around it (`--context` adds background such as who
was there); the words, not the audio, go to Anthropic through `claude`. An "&"
inside a word ("AT&T") where the other transcript has "and" makes no spot.
A name written with points ("A.T.&T." against "A.T. and T.") or with an "A"
apart ("AT&T" against "A T and T") can still be a spot. Beside another "and",
so can a name with a hyphen ("R&D-heavy" against "R and D heavy") and any the
other transcript does not have as exactly the same words, such as with a
filler inside it ("R&D" against "R uh and D") or its letters apart ("PG&E"
against "P G and E"). "Mr.", "Dr." and "vs.", with or without the point,
against "mister", "doctor" and "versus" make no spot either; all in capitals
they are other words ("VS Code" against "versus code").

Unless `--no-pick` is given, `transcribe` then runs that pick itself, on its
filled words against Parakeet's (`--pick-model`, default opus, and
`--pick-context` are `pick`'s `--model` and `--context`), so, with the pick on,
the transcript's words, not the audio, go to Anthropic through `claude`. Where
the reading picked has 5 or more fewer words than the transcript's, the pick
is guarded and the transcript's words stay. Where Parakeet's reading is 10 or
more words longer than the transcript's, counted as said (a spelled-out number
word by word), fillers and repeats aside, its words go in whatever the model
picks: the spot is restored. The pick never changes the exit code; a failure
in it, such as no `claude` on PATH, ends in one line (a retried `claude` call
is logged as a warning before it) and keeps the filled words. It does not run
with `--vote` or `--no-cross-check`, or where Parakeet cannot run, and
`--pick-context` with `--no-pick`, `--vote` or `--no-cross-check` exits 2.

`scribe disputes talk.transcript.json` writes `talk.disputes.md`: every spot
the pick recorded, and every span the fill filled or could not repair, each
with where it is, the reading the transcript holds and the engine that heard
it, and the reading set aside and its engine. It also lists every stretch of 3
or more words only the reference recognizer (Parakeet) heard, with its time and
words, where the transcript's pick recorded them; a transcript picked by an
earlier scribe gets them when it is picked again. `scribe pick` refuses a
transcript picked before, so give it the one from before that pick, with
`--sides-from` the picked one to reuse its picks, or run `scribe transcribe`
again. A stretch's words are counted as the pick counts them: fillers and
repeats aside, a number written in words as one, a contraction as the words it
stands for. A stretch where the transcript holds a filler is not listed, and
words a later fill from the same reference put in are listed only with the
fill; after more than one fill, so are the words any of them put in. No
recorded spot is left out; entries are ranked so the likeliest errors come
first:

- A, words missing on one side: a reading 5 or more words shorter than the other as the pick counts them, fillers and repeats aside; a guarded or restored pick; a filled or unresolved span; a stretch of 3 or more words only the reference heard.
- B, the pick was unsure or gave no answer.
- C, 4 or more words differ.
- D, 1 to 3 words differ.
- E, same words once folded; the difference is with the words around the spot (for example a number split differently).

`--clips` also cuts each entry's audio, 3 s on each side, into
`talk.disputes.clips/`, and each entry names its clip; it needs `ffmpeg`, and
reads `--audio` or the source audio, which must match its recorded sha256.
A failed cut leaves the clips directory and any earlier list as they were.
Not listed: shorter stretches only one engine heard and stretches only the
transcript's engine heard, unless the fill filled or flagged them, and words
both got wrong the same way. Unlisted text is unverified. The command sends
nothing over the network.

`transcribe` writes this list itself, without clips, beside `--out`
(`talk.disputes.md`) wherever its pick rewrites the transcript, and prints its
counts. Where the run rewrites `--out` but the pick does not, as with
`--no-pick`, `--vote` or `--no-cross-check`, or where the pick finds no spot
even though the fill filled spans, no list is written, and a list an earlier
run left there is removed. A link there to an input or to a directory stays,
named in one line, and a run that exits 2 before it changes `--out` leaves the
list as it was. The list never changes the exit code: a failure in it is one
line, and a list that cannot be written leaves none from an earlier run.

`turns` groups the words into speaker turns. A transcript that carries turns
but no words keeps its turns as they are.

By default `turns` then has a model correct who said what, one `claude -p`
call per ~700 words, six at a time (`--speaker-model`, default opus). The
words themselves never change; only their speaker labels can. It needs the
`claude` CLI on PATH, on its own subscription auth, and records model, prompt
version and per-chunk status in `talk.transcript.speakers.json`.
`--no-llm-speakers` skips it. A failed chunk keeps the diarizer's speakers and
prints one warning line; exit 4 means every chunk failed (artifacts are still
written), and exit 2 with no usable CLI names `--no-llm-speakers`.

## Keep the vocabulary of Claude Code sessions

`scribe terms hook` is a Claude Code hook. On each event it reads the tail of
the session's transcript and keeps the identifiers in it (file names, paths,
functions, commands, the repo and branch), so dictation into that session can
pass them to xAI as keyterms. A file cited with its line number, as in
`src/scribe/cli.py:120`, is kept without the number. A markdown link to a
file, such as `[notes](docs/notes.md)`, is read as its text and its target.
A call written with its arguments, such as `run_hook(payload)`, is kept as its
name.
The abbreviations
"e.g.", "i.e.", "a.m.", "p.m." and "and/or" are never terms, in any letter
case. It leaves out a term that holds a run of 20 or more lower-case letters
and digits, at least 3 of them digits, as a Nix store hash does. A file name
with no such run stays, even when its path holds one.
But a path is left out with its file name if one part of it, or all of it
without the slashes, looks like a mixed-case key, as in
`/nix/store/<hash>-source/Makefile`.
A `.`, `~` or `+` between a `:` or `@` and a letter, digit, `_` or `-`, as in
`web1:.config/Projects2/Makefile`, does not hide such a key: what follows the
mark is tested as if the mark were not there.
It writes under `$XDG_STATE_HOME/scribe`, else `~/.local/state/scribe`:

- `terms/sessions/<session_id>.json`: one session's terms, with counts;
  deleted after 7 days.
- `terms/current.txt`: one block per interactive session you prompted or
  started in the last 24 hours, most recent first. A block opens with the
  comment `# session <id> ranked <UTC time> expires <UTC time> {"cwd": ...,
  "titles": [...]}` (when you last prompted or started it, 30 minutes after
  that, its directory, and its 5 latest titles, `/rename` titles before
  automatic ones), then up to 60 of its terms, one per line, best first. The
  cap is per block, so the file as a whole can hold more terms than xAI
  accepts; `scribe serve` reads it block by block. The file stays within
  1 MiB, what serve reads from another host: a block that would pass it is
  left out. Nothing rewrites the file
  until the next hook event, so its reader drops a block once it expires;
  only the block of the session you are dictating into still counts after
  its expiry (see `scribe serve` below). A
  session contributes only once its transcript shows it is interactive, so a
  new session's terms join from its first prompt rather than from its start,
  and headless (`claude -p`) sessions are left out. A Stop event
  refreshes a session's terms, its last reply included even when the transcript
  does not hold it yet, without making it more recent.
- `prompts.jsonl`: every prompt you submit, with time, host, session and
  directory. It holds your prompts verbatim; delete it whenever you like. Past
  64 MiB it moves aside to `prompts.jsonl.1`, replacing the older one, so the
  last 64 MiB or more of prompts are always kept.
- `terms/hook.log`: one line per failure, started afresh past 1 MB. The hook
  prints nothing and always exits 0.

Install it in `~/.claude/settings.json`; `async` keeps it from delaying a prompt:

```json
{
  "hooks": {
    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "scribe terms hook", "async": true}]}],
    "SessionStart": [{"hooks": [{"type": "command", "command": "scribe terms hook", "async": true}]}],
    "Stop": [{"hooks": [{"type": "command", "command": "scribe terms hook", "async": true}]}]
  }
}
```

## Name speakers from their voices

`scribe voices` is the voice library's command group. It is off unless
`SCRIBE_VOICES_DIR` names the library's folder: an absolute path to a folder
that exists. When the setting is unset or empty, is not an absolute path, or
names no folder, every `scribe voices` command, `--help` of a subcommand
included, prints one line to stderr naming the setting and exits 2. With the
library set, bare `scribe voices` prints the group help and exits 0. Only
`call-finish` and `call-sweep` read the setting besides: with it set, each runs
`scribe voices apply` on a call's `.merged.turns.json` after its turns step,
except after a retry that recovers no chunk (below), if it fails no other chunk, and a
failure of that step never changes the exit code: an error voices apply reports
prints its own `scribe: <cause>` line to stderr, and any other failure, a bad
setting included, prints one line, `scribe: voices: <cause>`. The step holds
the library's lock as a scan does, so a `name`, `forget` or `calibrate` run
then exits 2.

```bash
scribe voices scan Calls/ [--dry-run]
```

`scribe voices scan PATH...` embeds, on this machine, each unnamed speaker
("Speaker N") of a `*.turns.json` file, or of each one directly inside a folder
(sync conflict copies like `call (2).turns.json` are skipped), and writes
`NAME.voices.json` beside it; a PATH that is neither exits 2. The audio is the
transcript's recorded path when that is absolute and exists, else the file of
that name beside the transcript, and must match its recorded sha256. The file holds the model key, the audio's path
and sha256, the `turns_fingerprint` and, per label, `segments`, `seconds`,
`intervals`, a `centroid` (null with `reason: "thin"` below 15 segments) and
`split_half`, a flag that the label may hold two voices when low. A file with
the same model key and fingerprint is current and skipped without reading
audio. A transcript that fails is one stderr line and the scan goes on; a
summary line counts scanned, current and failed; the exit is 0. `--dry-run`
lists what it would scan, then the count and hours of audio, and writes
nothing. A real scan holds the library's lock while it scans each
transcript, so a `name`, `forget` or `calibrate` run then exits 2; a scan that
finds the lock held fails that transcript only, and a rerun scans it. `--dry-run`
takes no lock. Likewise `apply` holds the same lock from its first read to its
last write, so a `name`, `forget` or `calibrate` run then exits 2; an `apply`
that finds it held exits 2 and writes nothing.

A merged call with exactly one labeled mic track is also scanned on the mic
side: the mic's words, in mic-clock order (an app word counts at its start plus
the merge offset, so it ends a mic segment where it falls on the mic clock),
make segments by the same rules, a second embed-only
worker run reads the first 30 of them in shuffled order from the mic
recording (sha256 checked before decode), and with 15 or more vectors the scan
writes a `kind: "self"` entry named after the mic track's label, trimmed (`Me`
by default), to the library; an empty label enrolls nothing. Only a merged
call is used because there the mic is the operator. The id is the first 16
hex digits of the sha256 of
`self`, the mic audio's sha256 and the model key, so a rescan writes no second
entry, though the first one's file was renamed; a self entry of that recording
under another label (forget it to enroll the new one), or another file at the
entry's name, fails the transcript. That call's voices file gains `mic`: `label`,
`segments`, `seconds`, `entry` (the entry's file name, or null with `reason:
"thin"`); the mic centroid is never written to it. A failed mic run fails the
whole transcript, writes no voices file and is retried by the next scan. `name` refuses a PERSON that matches the name of
a self entry in any case; `list` prints a self name as `NAME (self)`; `forget
NAME` deletes self entries of that name too.

`scribe voices apply TURNS.json` scans first when the voices file is missing or
stale, scores each stored centroid against each library name's prototype (the
unit mean of its current-model entries, a self entry only once it counts, never
an entry of this recording), and writes a `match` into each label's record: the
`scores`, `best`, `runner_up`, `margin`, `T`, `M`, the `calibration` file and a
`decision`. A label is named only when its best score is at or above T and leads
the runner-up by M (`named`; otherwise `below_threshold` or `within_margin`),
each name once: a name another label won or a record of the file holds is
`taken`, and a self name on a merged call or a name already a turn label is
`excluded`. With no calibration a stored centroid's decision is `uncalibrated`
(`no_library` when no library name can score it), nobody is newly named, and
`turns.json` and the markdown are not rewritten. A named record gets
`named.by: "matched"`, a null `centroid` and `reason: "named"`. The voices file
is always rewritten; `turns.json` and the markdown are rewritten, with the names
in their turns, only when that changes them, and a label keeps its own while
another label of the turns already reads as its name.

```bash
scribe voices name Calls/call.turns.json "Speaker 2" "Ann Lee"
scribe voices list
scribe voices show Calls/call.turns.json
scribe voices forget "Ann Lee" --in Calls/
scribe voices forget --unnamed --in Calls/
```

`scribe voices name TRANSCRIPT LABEL PERSON` enrolls the stored centroid of one
speaker record; TRANSCRIPT is the `.md`, `.turns.json` or `.voices.json` path.
LABEL is the record's label or the name a label renders as, such as `Bob` for
`Speaker 1` after `voices apply`; the record is the same.
It writes `SLUG.ID.voice.json` into the library folder, never rewriting a file,
then rewrites the voices file with that record's `centroid` null,
`reason: "named"` and `named`. A rerun after a failure between the two writes
finishes the voices file. A label a forget or purge cleared (`reason`
`"forgotten"` or `"purged"`) is named the same way: its stored intervals are
embedded again in one worker run, and a voice that embeds thin is refused.
PERSON may not be empty, hold a line break, `,`, `|`,
`<` or `>`, read like a speaker label (`Speaker 2:` and `**Speaker 2**` too),
differ from a library name only in case, or already have an entry from another
label of the recording; LABEL must
hold a stored centroid no other name's entry or its sync conflict copy holds;
every library file must be readable; and the voices file must be of the
transcript's audio and current with its turns (rescan it after a relabel): else
exit 2, one line. `list` and `show` read only `SLUG.ID.voice.json` files.
`scribe voices list` prints one line per name: its entries and seconds of
speech, and on a self line `; K held: REASON` per reason a self entry does not
count (see the self entries below). `scribe voices show TRANSCRIPT` prints one
line per speaker record: its speech, its state, then `, decision D` when `apply`
stored a decision for it, the three closest names among entries of other
recordings, and the start of its longest turn; it exits 2 after a relabel, as
`name` does.

`scribe voices calibrate FOLDER...` measures the library and the voices files
directly in each FOLDER and writes `calibration.STAMP.SHA8.json` into the
library, once and never rewritten. T, the threshold, is 0.60 or 0.02 above the
highest impostor score, whichever is higher, until 200 certain impostor pairs
(named entries of two names and two recordings) stand on their own. While none
exists, pairs of one voices file's centroids stand in for them, those above the
median `split_half` dropped. M, the margin, is 0.05 until 20 certain genuine
pairs (two entries of one name from two recordings, each named or a counted
self entry) give the 5th percentile margin, never below 0; a recording counts
once per name, though it has a named and a self entry. M stays 0.05 while
fewer than 2 entries have a margin: an entry has one when its name and another
name both have entries of other recordings. Of several current-model
calibration files the one with the most certain pairs is used, then the later
`made_at`, then the file name. A FOLDER that is not a folder exits 2. While a
`name`, `forget` or `scan` holds the library, `calibrate` exits 2 and writes nothing.

Self entries (your own voice, from the mic side of a merged call) are in
shadow mode until `calibrate` has run: with no calibration, every one is held
as `uncalibrated`. The seed host is the host of the earliest self entry, and
its entries are the home entries. With fewer than 3, all are held as
`seeding: N of 3`. The first 3 must agree pairwise at or above T, else all are
held as `the first 3 disagree (lowest pair X)`. Each later home entry counts
when it scores at or above T against the unit mean of those counted so far,
else it is held as `below T against the self prototype (X)`. An entry made on
another host is held as `made on HOST, no cross-host measurement yet` until the
calibration in use records `cross_host_self` for that host, which `calibrate`
writes from that host's entries' scores against the seed host's prototype;
then it takes the same test. While the seed host is one that `cross_host_self`
records, those scores are against another prototype and no host is measured.
`calibrate` counts the self entries with the new T. Counted seed-host entries
make genuine pairs; in their margins, another label only self entries hold is
not another name. The `echo` statistics are the counted self prototype's scores
against every stored centroid of the voices files that have a mic record; they
never enter T.

`scribe voices forget NAME --in FOLDER...` deletes every library file whose name
holds `.voice` and ends in `.json` and whose `name` is NAME in any case
(conflict copies included), and nulls, with `reason: "forgotten"`, each
centroid in a voices file directly in a FOLDER that scores 0.60 (or T when the
calibration in use has a T below 0.60 and the voices file is of its model) or
more against NAME's voice or equals one of its entries, and marks a record
named NAME forgotten. It deletes the temporary files a killed write left. A file
it cannot read or parse, or a file of NAME with no vector it can read, stops it
before it deletes an entry: exit 2. `--unnamed` nulls every stored centroid
instead, with `reason: "purged"`. `name` and `forget` exit 2 while another of
them holds the library. Where a cleared name was rendered in the `.turns.json`
and `.md` beside a voices file, a forget writes both back with the scanned
labels (names it did not clear stay as they were shown), and the voices file
keeps the scanned fingerprint. An output that links to a recording, into the
library or into a folder it reads, or a voices file that is a link, stops it
before it writes that call: exit 2. So does a `.turns.json` or voices file that
changes while it writes them back, and each output it wrote that still holds
what it wrote gets its earlier text back. A forget leaves copies in
the synced folder's trash and version history, and the name where it was
rendered in any other `.md` or `.turns.json` file.

## Inspect the schema

```bash
scribe schema > transcript.schema.json   # the JSON Schema every stage reads and writes
```

## Clean up a transcript

```bash
scribe cleanup talk.transcript.turns.json \
  --speaker "Speaker 1=Ann Lee" --glossary "ackme=Acme"
```

Writes `talk.transcript.clean.md` (provenance header plus cleaned text) and
`talk.transcript.cleanup.json` beside it. Needs the `claude` CLI on PATH, on
its own subscription auth. Exit 0 is clean. Exit 3 means a number went missing,
changed or was added, a word ended up under another speaker, or a chunk's reply was
malformed (the chunk then keeps its input text uncleaned, and the sidecar's
`malformed_chunks` names the cause), and both files are written anyway;
`--allow-number-drift` and `--allow-speaker-moves` downgrade the number and
speaker cases to 0. A number that survives but appears fewer times, as when
cleanup merges a restated phrase, is listed under `numbers_reduced` with a
warning; alone it does not change the exit code, but beside a number cleanup
added it reads as a changed number and exits 3. A number cleanup added with
none missing or reduced (as "about half" cleaned to "about 50%") also exits 3,
with a `new after cleanup` warning.
The number check reads "half a percent", "half of a percent" and "half percent"
("per cent" too) as 0.5 percent, so "0.5%" written for one is no difference.
A "half percent" after a number and "and", as in "one and half percent",
belongs to that number and is not read.
After a number and "and", "one half" reads as "a half" does, so "2.5" written for
"two and one half" is no difference.
With a comma or no number right before that "and", "one half percent" is 0.5 percent.
The day of a date takes no "one half": "on May 5 and one half of it" holds a 5.
A number in words that ends in "hundred", "thousand" or a larger such word takes that
"one" itself: "two hundred and one half percent" reads as 201 and 0.5 percent, so
"200.5%" written for it is a difference.
An ordinal from 1st to 99th that one side has in words and the other in digits,
as "tenth" and "10th" or "October tenth" and "October 10", is no difference.
A number after a month that has no suffix and does not end its phrase is such an
ordinal only when the same word follows both: "May 10 euros" is no "May tenth".
A `--glossary` or `--glossary-file` correction counts as the same word: with "ackme=Acme",
"May tenth Ackme" cleaned to "May 10 Acme" is no difference. Only the first word of each
right side is compared.
A number said twice running counts once, as a stutter, unless the second is the
size in a measure: "ten ten-year loans" cleaned to "10-year loans" lists 10 there.
A count right before an equal ordinal, as in "3 3rd-party loans", is no stutter either.
A number that the cleaned text has more often than the input, each repeat counted, is
listed as added. Where both texts have equally many numbers, no stutter is taken as
removed, and a number that the cleaned text has less often is listed too.
The exception is a false start of the number said next, as the "86" in "86, 86,400": it is
no number of its own, so it is not listed when it is gone. These two rules do not count
"fifty cents" written as "$0.50", or the reverse, as a change. The same goes for "five
euros" and "€5", and for "ten o'clock" and "10:00".
The measures the check knows are day, week, month, year, page, mile and foot: in "ten
ten-minute calls" the repeat still counts once.
A sentence end that cleanup puts between a count and its equal size adds no number
where a hyphen ties the size: "five five page reports" cleaned to "5. 5-page reports".
Exit 2 is a bad input or a backend failure. `--max-budget-usd` is the ceiling for ONE
call, and there is one call per chunk, with a floor near $0.10 a call.

`--curated PATH` also writes a reading copy of the same words, each turn as
`**Speaker | HH:MM:SS**` over its cleaned text; a turn holding words a fill
pass inserted (the cross-check or `scribe fill`) opens with a bracketed note of
when; a fill that spans several turns is noted once, on the first. `--front FILE` puts
that file's text, exactly as written, at the top of the reading copy, above a
`---` rule.

## Transcribe a call recorded as two tracks

Record your microphone and the call app to two files, and `scribe merge` puts
the two transcripts back together. Every word from your microphone is labeled
as yours (`Me`, or the name `--me` gives), and the call app's speakers keep
their own labels. Sound from your speakers can reach the microphone, so a
microphone word is dropped when a call app word with the same text, not
already matched to another, starts within 0.25 s of it (rule `bleed-1`).

Audio Hijack, a paid macOS app from Rogue Amoeba for macOS 14.4 or later,
records the two files. Make one session per call app (Zoom, Microsoft Teams,
Ferdium, or Google Chrome for Google Meet), with two chains:

- an Application block set to the call app, with Include audio input and Split
  between channels off, into a Recorder block and then an Output Device block,
  so you still hear the call: the far side;
- an Input Device block set to the microphone you speak into, built in or a
  headset, into a second Recorder block: your side.

In each Recorder's Quality menu or Advanced Format Options, pick AAC at a high
bitrate with the .mp4 container. An hour of AAC stays far under the 500 MB
that `transcribe` accepts, and speech to text is no more accurate on a
lossless recording. Rogue Amoeba's formats page says the .mp4 container saves
audio continuously, so a crash does not lose the recording, and .m4a does less
to protect against one. Give the two Recorders file names that tell the sides
apart. Run starts both recordings and Stop ends both, so the files cover the
same span. A browser's tabs cannot be captured one at a time, so for Meet in
Chrome, close the other tabs that play sound; Safari's Add to Dock instead
makes a site its own app, which an Application block can capture alone.

```bash
scribe transcribe call-mic.mp4 --no-diarize   # writes call-mic.transcript.json
scribe transcribe call-app.mp4                # writes call-app.transcript.json
scribe merge call-mic.transcript.json call-app.transcript.json --me "Ann Lee"
scribe turns call-mic.merged.json
```

`merge` gives every microphone word one speaker, so that side needs no
diarization; the call app side keeps it, since its speakers are the ones
`merge` keeps apart. `transcribe` uploads each file to xAI as it is.

`merge` takes the microphone's transcript first. It refuses two transcripts
whose durations differ by more than 2 s, as not two sides of one call, and two
wordless transcripts. When one side is wordless, `merge` keeps the other
side's words and prints a line naming the wordless side. Read that line: the
side was muted or missed by the recording, as when the Application block names
the wrong app. A finished merge still prints its path and exits 0 when writing
that line or the summary to stderr fails. Files from one Audio Hijack session
need no offset; for files recorded apart, `--offset SECONDS` gives how much
later the microphone runs.
When the microphone's words repeat the call app's at a steady offset other than
the one applied, `merge` prints a second line naming that offset and does not
apply it.
It writes `call-mic.merged.json` beside the microphone's transcript, or the
path `--out` gives, and prints a line counting the words kept and dropped. A write
that fails partway (a full disk) leaves a regular output file as it was. On
a merged transcript, `turns` runs its speaker pass and its audio naming on the
call app's words alone, the audio naming in `call-app.mp4` (read from where
`transcribe` was run, or given as `--audio`); the microphone's words keep the
`--me` label.

On a Mac, `scribe call-watch` presses Run and Stop for you. It starts an Audio
Hijack session, `Call` unless `--session` names another (changing the name leaves
a run of the old session going), 3 s after a call app
takes the microphone, and stops it 30 s after the last one lets go. If the
session does not start or stop, you get a notification and it tries again. This
needs Audio Hijack's "Allow execution of external scripts" setting (Settings,
Advanced). The listed apps are Chrome, Zoom, Microsoft Teams, Ferdium,
FaceTime and phone calls. Recording runs whenever a listed app holds the microphone, so a
browser's use of the microphone for anything else also records; `--app` replaces
the list. One session serves every call app, so that session captures
system-wide audio, as `contrib/audio-hijack/Call.ah4session` does. The session
must record a microphone, which is how the watcher sees that it runs. While
another Audio Hijack session holds the microphone, the watcher cannot see a
start or stop take effect, so it may warn and resend.

At start, and before each start it sends, the watcher also reads Audio Hijack's
`Sessions.plist` (read-only) and compares the session with the shape
`Call.ah4session` ships: the same blocks, recorder file names and connections,
and an enabled Stop automation. Each difference is logged as a warning at every
check and notified once. The devices and the recorder folder are not compared,
since they differ per Mac. A plist it cannot read is one warning, and the
watcher carries on.

`contrib/audio-hijack/scribe-call.ahscript`, the session's Session Stop
script, runs `scribe call-finish MIC APP` (with `--to PUBLISH_TO` when that is
set), which publishes the call's two files as `call-publish` does, transcribes
and merges them, and writes its turns, then runs voices apply on them when
`SCRIBE_VOICES_DIR` is set. It exits 0 when every step succeeds or
the pair is already merged (its mic file's `.merged.json` is a file newer than
the call's receipt, which `call-sweep` passes, or, with no receipt, newer than
the mic file; when the mic file is newer than that `.merged.json`, it must
still be the one the `.merged.json` was built from: its sha256 is the one in
that file's mic track, or, when the file has none, its md5 is the receipt's),
3 when another publish holds the lock (nothing
done), 2 before
any step when a transcript or merged path it would write is a directory, a
recording or the other's path, and otherwise with the exit code of the step
that failed. A publish that fails for another reason
is logged, and the steps go on with the files where they are. A redo renders again the
`.merged.srt` and `.merged.vtt` files that already exist. A caption that is a symlink or
has a second hard link is rendered only when the file it names already begins as a caption
of its format. One that it cannot write, or that is a recording, a transcript or another
file the call writes, is left as it is. A sweep that runs `turns` on a merge `call-finish` left undone
renders those captions again the same way.
`turns` writes its markdown after the captions, so a caption it fails to write leaves the call
undone and the next sweep renders it again.
Point the Recorders at a local folder and name the synced one (Google Drive,
say) in the script's `PUBLISH_TO`: a sync client watching the folder a
recording grows in uploads partial copies of it over and over during the call.
At Stop, `call-finish` first publishes the pair as
`scribe call-publish MIC APP --to DIR` does, which moves both files into DIR
whole: each is copied to a `.part` name in scribe's state folder (in DIR when
that is on another volume) and checked, given the source's creation and
modification times, and renamed into DIR, and the sources are moved last
into `published/` in the recorder folder, kept as they are and never
deleted by the publish, since the sync client can cancel the upload of a copy
and delete it; only `call-sweep` deletes them, once Drive confirms both stems.
A publish is refused while the state folder is inside DIR on the same volume,
since the sync client would see each `.part` there before it is complete, and
while DIR is another mount of that volume, since no rename crosses two mounts.
It never overwrites a file: when DIR already holds another recording
under a name, the pair goes under the next free number (`... mic 2.mp4`,
`... app 2.mp4`), as a second run in the same minute is named. Before moving
the sources it leaves a receipt in the recorder folder (`Call 20261118
0958.published.json`) naming the published paths and their md5s, and a later
run whose sources are gone prints those paths only while the files there still
match it. A rerun finishes what a failed run left. `call-publish` run on its
own exits 0 after a finished publish even when stderr cannot take its log. Runs
take turns on one lock
in scribe's state folder; a run still waiting after 300 s exits 3 with nothing
done, and the Stop script then leaves the recordings alone. With `PUBLISH_TO` empty the files stay where they
were recorded. Either way `call-publish` writes a sidecar beside them, named
for the pair (`Call 20261118 0958.json` for `Call 20261118 0958 mic.mp4` and
`... app.mp4`, the names the shipped session gives, or `Call 20261118 0958
2.json` under a number), and prints the two paths it left them at:

```json
{"schema": "scribe.call/1", "start": "2026-11-18T09:58:02-05:00",
 "end": "2026-11-18T10:41:17-05:00", "host": "studio",
 "stems": {"mic": {"name": "Call 20261118 0958 mic.mp4", "size": 41210533,
                   "md5": "9e107d9d372bb6826bd81d3542a419d6", "duration_ms": 2595012},
           "app": {"name": "Call 20261118 0958 app.mp4", "size": 41377020,
                   "md5": "e4d909c290d0fb1ca068ffaddf22cbd0", "duration_ms": 2595034}}}
```

`scribe call-sweep FOLDER --to DIR` runs `call-finish` once on each call that
FOLDER, the recorder's folder, left unfinished, and exits 0 (2 when FOLDER
cannot be listed). A `Call ... mic.mp4` file whose `app` partner is there and
whose modification time is at least 10 min old is a pair whose publish failed: it
is finished with `--to DIR`, unless the call-watch marker of `--session`
(default `Call`) reads `sent` or `confirmed`, which means a recording is on. A
`*.published.json` receipt at most 7 days old (by its own modification time)
whose mic source is gone from FOLDER and whose published mic file has no
`.merged.md` that counts as done is finished where the receipt
says, with no `--to`. A published mic file with a `.merged.json` that does not
count as done has no `.merged.md` that counts as done, whatever the `.merged.md`
says: a mic file replaced after its outputs is finished again though the old
`.merged.json` was rendered again to a newer `.merged.md`. A recorder clock that
ran ahead dates the mic file past
every output, and a call published again after its outputs has a receipt newer
than they are, so with a receipt an output counts as done only when it is newer
than the receipt. When the published mic file is newer than that output, the
output counts as done only when the mic file is still the one the `.merged.json`
was built from: its sha256 is the one in that file's mic track, or, when the file
has none, its md5 is the receipt's. A mic file replaced after its outputs (new
bytes, even the receipt's) is finished again, and one whose clock ran ahead or
that a redo built the outputs from (same bytes) is not. `call-finish` skips a call whose
`.merged.json` counts as done by that rule (with no receipt, when it is newer
than its mic file), so when the mic file it leaves has such a `.merged.json`
and no `.merged.md` that counts as done, the sweep runs `turns` on that
`.merged.json`, then voices apply on its turns when `SCRIBE_VOICES_DIR` is set.
A published call whose `.merged.speakers.json` lists failed chunks in
`chunks_failed` (the speaker pass fell back to the diarizer's speakers, as when
claude is logged out) has no `.merged.md` that counts as done either, so the
sweep runs `turns` on it again within the same 7 days.
When the speaker pass had listed failed chunks on this `.merged.json` and the new
run lists the same `chunks_failed`, the run recovered no chunk and no voices
apply follows it: `turns` still writes the names the call's `.voices.json` holds
when that file fits the new turns. When the two lists differ and `turns` exits 0,
voices apply follows the run, even one that recovers no chunk and fails another.
`turns` exits 4 when every chunk failed.
The `.merged.md` that `turns` renders from a call's `.merged.json` opens with a
`<!-- scribe merge sha256:... -->` line that names the sha256 of that file. A
`.merged.md` whose line names a file other than the `.merged.json` there now does
not count as done, whatever its modification time, so a render of an earlier merge
that lands late is rendered again. A hand edit that keeps the line of the current
merge counts as it did before. The `voices apply`, `voices name` and
`voices forget` commands keep that line in a markdown they rewrite. A `.merged.md`
without the line, such as an older one or one whose line was removed by hand,
counts by the rules above.
A list beside a `.merged.md` whose merge line names another file is of that
earlier merge, not one the speaker pass had listed on this `.merged.json`.
A call whose `.merged.json`, `.merged.md` or
`.merged.turns.json` is the same file as its mic or app stem (a hard link or symlink) runs
no step: the sweep writes `scribe: call-sweep: <output> is MIC` (or `APP`) to
stderr and goes on. A direct `call-finish` whose mic or app stem is at the
`.merged.md` or `.merged.turns.json` path exits 2 before any step, and so does one whose
output path is a link to the original its own publish just moved into `published/`. A link to
that original made at a transcript, `.parakeet.json`, `.disputes.md`, `.merged.json`,
`.merged.md` or `.merged.turns.json` while a step runs makes the step that would write through
it exit 2 and leaves the original as it was.
One call's failure
is logged to stderr and the sweep goes on. A published call whose two
transcripts both have no words exits 2 at its merge, but `call-finish` first
writes a one-line `.merged.md` saying so, which ends its retries; a wordless
pair whose publish failed is still tried again at every sweep. Before it
writes that line, `call-finish` removes an earlier recording's `.merged.json` and
the `turns` files it wrote from it; an `.srt` or `.vtt` file, which a call with
no words never renders, stays. When the mic file changes while `call-finish` transcribes it, `call-finish`
merges nothing and exits 1, so the next sweep finds the call due and runs it again. A `.merged.json` that is
there but cannot be looked at (an I/O error, say) makes `call-finish` exit 2 before any step, so the
next sweep tries the call again. Once a pair
whose publish failed has
published and its `call-finish` has succeeded, the `.transcript.json`,
`.merged.json` and `.merged.md` files a run in place left beside it in FOLDER are
removed; when its `call-finish` fails, they stay. With `PUBLISH_TO` set, the Stop
script runs the sweep on the mic file's folder after `call-finish`'s end line,
in the same detached shell. That shell holds a lock (`lockf`, on
`~/Library/Caches/scribe-call.lock`) until it ends, so the work of overlapping
Stops runs one after another, and the sweep never starts a second `call-finish`
(a paid transcribe) of a call that a Stop's `call-finish` is still working on.
When that call published and a later step failed, the sweep tries it once more
at once.
A published stem missing from its folder is copied back from its held original in
`FOLDER/published/` when that file's md5 is the receipt's, whatever the receipt's age;
the held originals stay.
After that the sweep deletes the held originals of a receipt of any age only when both
published stems carry the Drive item id (extended attribute `com.google.drivefs.item-id#S`)
and each stem's md5 is the receipt's; otherwise the pair stays held.
A held pair with a stem Drive has not confirmed is named on stderr, one line each:
`scribe: call-sweep: held <mic file> for <hours> h: <side> not confirmed by Drive`
(`<hours>` the whole hours since the receipt's modification time, `<side>` `mic`, `app` or
`mic and app`).
The line is written also for a receipt whose reinstall failed, such as one whose Drive folder is gone.

`start` is the mic file's creation time (on Linux, its modification time less
its length), `end` the later of the two modification times. A reader of the
synced folder knows it holds the whole pair when both files' size and md5
match the sidecar's.

## Dictate with scribe serve

```bash
export XAI_API_KEY=...   # required; never logged or written into an artifact
scribe serve             # listens on http://127.0.0.1:8765
```

A local endpoint for dictation apps that speak OpenAI's transcription API. In
VoiceInk, Settings -> AI models -> add a custom cloud model with endpoint
`http://127.0.0.1:8765/v1/audio/transcriptions`, any API key and any model
name. The audio goes to xAI only, and the text comes back in about a second
for a 10 s utterance. It listens on loopback only, and refuses any request a
web page could send.

The terms file (`--terms`, default `~/.config/scribe/terms.txt`) holds one
term per line, sent to xAI to bias recognition; a `#` at the start of a line or
after a space starts a comment. A line `heard => written` is an alias that
rewrites what xAI heard:

```text
# terms
VoiceInk
modules/darwin/base.nix
herder => herdr
```

A run of up to 4 words whose letters and digits spell an identifier-shaped
term comes back as the term ("voice ink" becomes "VoiceInk"). Identifier-shaped
means a digit, a capital after a lowercase letter, or punctuation inside it, and
at least 3 letters and digits; so `TODO`, `c++` and `.bashrc` are sent to xAI but
never snapped to. Use an alias for those. A possessive "'s" on the run is kept:
"voice ink's" becomes "VoiceInk's", with the apostrophe as it was heard. An
alias does the same: with `herder => herdr`, "herder's" comes back as "herdr's".
An alias whose written side ends in "'s", such as `mcdonald => McDonald's`, gets
no second one, and with `joe => Joe's Diner` a dictated "Joe's Diner" stays as it
is. The file is re-read when it changes.

`--override-terms FILE` names a second file in the same format, yours to edit
when `--terms` is generated elsewhere: append `heard => written` and the next
dictation uses it. Its aliases are tried before the terms file's and its terms
are sent first; a term in both is sent once, spelled as yours spells it. It
never stops serve: a missing file gives no terms, and one that is malformed,
over 100 terms, over 1 MiB (1,048,576 bytes), unreadable or not a regular file
logs an error and keeps its last good read. The next dictation re-reads it
after any change the file system records, even one that keeps its size and
modification time (`cp -p`, `rsync -t`) or a `chmod` that makes it readable.
serve never writes it. `GET /health` shows its path, state (`ok`, `missing` or
`failed`) and counts; `result.json` records its term count.

The words in VoiceInk's Dictionary come next, snapped the same way. VoiceInk
sends them only to its built-in providers, never to a custom model, so serve
reads them from VoiceInk's store itself on every dictation, never writing to it
(`--voiceink-dictionary FILE`, default
`~/Library/Application Support/com.prakashjoshipax.VoiceInk/dictionary.store`);
a word added in VoiceInk counts from the next dictation. A word the file already
holds, in any case, keeps the file's spelling, and the words take only the
keyterms the file leaves free. A missing store gives none, and
`--no-voiceink-dictionary` reads none. `GET /health` shows the store's path,
state and word count; `result.json` records the words sent.

The terms of your live Claude Code sessions follow these, snapped the same
way: from this machine's `terms/current.txt` (see above) and from each
`--session-terms-host HOST`, whose file is read over
`ssh -o BatchMode=yes HOST` every 3 s in the background, so a dictation never
waits on it. A host that stops answering keeps its last list until each
session's block expires. From each file it leaves out a term with a hash or key
shape that the hook refuses (a run of 7 or more hex digits in one case, at least
one of them 0-9; a run of 20 or more lower-case letters and digits, at least 3
of them digits; a mixed-case or capitals-and-digits key; or a known key prefix
followed by key material), so a host with an older hook cannot send one.
It leaves out the abbreviations that are never terms (see above) as well.
Sessions take turns, most recently prompted first, up to xAI's 100 keyterms; the
file's terms and the Dictionary's words always go first. `--no-session-terms`
sends none. `GET /health` shows each source's live sessions, terms and the age
of its last read.

On macOS, each dictation also asks Ghostty which tab is focused, waiting at most
0.25 s for the answer. When it shows a Claude Code session on this machine,
that session's terms come right after those, up to 24 hours after its last
prompt. The session is picked only when it alone holds the tab's title, now or
as an earlier title, and works in the tab's directory; an untitled tab, a title
two sessions share, or a slow or failed query picks none. No query runs while
no session here was prompted in the last 24 hours. The first query brings up
macOS's one-time Automation prompt asking to let the program running serve
control Ghostty; until it is allowed, the log shows
`serve.focus_failed error=slow` while the prompt waits for an answer, or
`error=-1743` once it is denied. `--no-focus` turns this off.
Each request's log line and `result.json` say whether focus found a session
and how many terms it gave, not which; `GET /health` shows the last query's
outcome. `result.json` also lists, under `session_term_names`, the session term
names sent to xAI from each source, in the order sent; session ids, tab titles and
working directories are not kept, not even inside a term.

Each dictation (the audio, xAI's reply and `result.json`) is kept under
`--keep`, default `~/.local/state/scribe/serve`, newest 1000; `--no-keep`
keeps nothing.

## Quick start

```bash
uv sync
make check
```

### Nix users

The flake exposes two dev shells, two venv packages, plus `nix fmt` and `nix flake check`:

```bash
nix develop              # default: python + uv + make. `uv sync` populates .venv.
nix develop .#pure       # uv2nix editable venv. No .venv. Worktree edits live.
nix build .#default      # runtime venv: project + [project.dependencies]
nix build .#dev          # dev venv: adds [dependency-groups].dev (pytest, ruff, ...)
nix fmt                  # treefmt: nixfmt + shfmt + yamlfmt (python: `make fix` owns ruff)
nix flake check          # statix + treefmt/shellcheck + gate matrix + pytest-in-closure
```

Entering a dev shell also **arms the pre-push gate** when that is provably
safe: `.githooks/install` sets `core.hooksPath` to the tracked `.githooks/`
dir — but only in a repo spawned from this template, with no existing hooks
or `hooksPath` convention that the setting would silently disable (it prints
the manual command instead of arming when in doubt). Once armed, `git push`
scans the pushed commits with gitleaks and against the private-term list at
`~/.config/scribe/private-terms` (if present), then runs
`make check` + `nix flake check` — the latter builds the uv2nix
closure, which takes minutes when cold. Bypass one push with
`git push --no-verify` (or `SCRIBE_SKIP_PREPUSH=1 git push`); unarm with
`git config --local --unset core.hooksPath`.

Pick `default` for daily work — `uv add` / `uv lock` / `uv run` all mutate state
naturally and `make check` is the same command as the non-Nix path. Pick `.#pure`
when you want fully Nix-resolved deps with one-step onboarding; the trade-off is
that `uv.lock` changes require exiting and re-entering the shell so Nix can
re-resolve. The `packages` outputs are for nixpkgs PRs, NixOS modules, or
downstream Nix consumers — not needed for daily work.

direnv auto-activation: edit `.envrc` to uncomment `use flake`, then `direnv allow`.

uv remains the source of truth — `pyproject.toml` + `uv.lock` drive everything.
The Nix layer is a lens, built via [uv2nix](https://pyproject-nix.github.io/uv2nix/).

## What's in here

| File | Purpose |
|---|---|
| `pyproject.toml` | uv deps + ruff strict + basedpyright strict + pytest config — single source of truth |
| `AGENTS.md` | Contract for AI agents. Stack banlist + inner loop + divergence guide. |
| `CLAUDE.md` | Symlink → `AGENTS.md` (compat shim for tools that read CLAUDE.md only) |
| `Makefile` | `make check` = full inner loop. CI runs the same command. |
| `src/scribe/turns.py` | Canonical stage shape — copy for new stages |
| `tests/test_turns.py` | Canonical test shape — copy for new tests |
| `src/scribe/errors.py` | Domain error hierarchy |
| `.github/workflows/ci.yml` | CI runs `make check` + the gate probes; nix path (build + flake check) when `flake.nix` exists |
| `.githooks/` | Pre-push gate (`pre-push`) + its guarded installer (`install`); armed by the dev shell, regression-tested by `scripts/check-gate.sh` |
| `scripts/check-gate.sh` | Hermetic probe matrix for the gate (runs in CI and as `checks.gate`) |
| `flake.nix` + `.envrc` | Optional Nix layer: `default` (uv-managed) + `.#pure` (uv2nix editable) dev shells; `packages.{default,dev}` venvs |

## Philosophy

One tool per concern, banned substitutes, strict types at the boundary,
canonical examples to pattern-match against. The contract lives in
[AGENTS.md](AGENTS.md) — including the "Appropriate divergence" section for
libraries / CLIs / scrapers / data pipelines / one-off scripts.

## Related work

- [Ranteck/PyStrict](https://github.com/Ranteck/PyStrict-strict-python) —
  strict-mode template that inspired the type-checker config here.
- [osprey-oss/cookiecutter-uv](https://github.com/osprey-oss/cookiecutter-uv) —
  heavier mainstream alternative (cookiecutter + extensive Jinja templating).
- [astral-sh/uv](https://github.com/astral-sh/uv),
  [astral-sh/ruff](https://github.com/astral-sh/ruff),
  [DetachHead/basedpyright](https://github.com/DetachHead/basedpyright) —
  upstream tools.

## License

MIT. The word list src/scribe/data/common_en.txt.gz is derived from wordfreq's data
and is licensed CC BY-SA 4.0; see src/scribe/data/NOTICE.
