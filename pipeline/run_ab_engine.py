#!/usr/bin/env python3
"""subgen pipeline runner: the pass ladder (turbo -> parakeet-ultra disputes -> large-v3/turbo tiebreak + word vote).

  python pipeline/run_ab_engine.py --input <video|wav> --passes 1,2,3 --vote word-turbofb-tb --prime-file terms.txt

Passes (ladder.py): P1 whisper-large-v3-turbo -> usable SRT; P2 + parakeet-ultra, finds disputed spans (cache
only, no SRT change); P3 name-primed large-v3/turbo tiebreak + word vote -> better SRT. Stage-major over all
inputs: every model loads once per run. Resumable and idempotent; --force-pass N redoes pass N and later.
The SRT is replaced atomically, and only through the upgrade gate (see ladder.py).

Generic mode only: the terms in --prime-file (names, rare words; may be empty) are the only known names.

Environment:
  SUBGEN_DATA   data root (default: <repo>/data). Outputs go to $SUBGEN_DATA/runs, the single-run lock lives there.
  HF_HOME       Hugging Face cache (models are fetched with pipeline/models.py or on first use).

Output, per input stem: <stem>.ab-engine.<lang>.srt, .timings.json, .passes.json and caches under runs/.
Single-GPU guard: runs/.lock (flock); a second instance prints [lock] and exits 0.
"""
import argparse
import atexit
import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_ROOT = Path(os.environ.get("SUBGEN_DATA") or REPO / "data").resolve()
OUTROOT = DATA_ROOT / "runs"
sys.path.insert(0, str(HERE))

import consensus_engine as CE  # noqa: E402
import ladder as LD  # noqa: E402
import precision as PR  # noqa: E402 (priming text -> ad hoc lexicon)
import languages as L  # noqa: E402
from subtext import DOT_PAT, EMPTY_PAT, is_hallucination, src_pat, ts_to_s, wrap_text  # noqa: E402

# ---- run supervision: per-stage caps / watchdog / lock / quarantine ----
NO_OUTPUT_TIMEOUT = 1200  # hang watchdog: kill a stage whose child log is silent this long
HB_INTERVAL = 60          # heartbeat cadence (s)
LOCKFILE = OUTROOT / ".lock"
MANIFEST_FIELDS = ["stem", "status", "wall_s", "cues_final", "src_count",
                   "gate_why", "attempts", "updated_ts"]
QUARANTINE_AFTER_ATTEMPTS = 2

MIN_DUR, MAX_DUR, MAX_CPS = 1.0, 7.0, 20.0
MIN_GAP = 0.04
WORD_LOSS_MAX = 0.02  # more non-junk words lost than this = FAIL
MAX_CPS_KEEP = 25.0   # preserve_words: carry overflow only above this CPS
SONG_MIN_TOKENS = 6
SONG_REP_RATIO = 0.8
SONG_CAP_S = 4.0

# Clean-step drop rules. subtext.src_pat() (per language) catches credit lines; the whole-cue one catches a broadcaster credit.
SRC_WHOLE_PAT = re.compile(r"soci[ée]t[ée] radio-canada\.?", re.I)
NUM_ONLY_PAT = re.compile(r"^[\d\s.,!?…\-]+$")


def is_src_cue(text: str) -> bool:
    """Credit cue: a subtitle-credit mention (per language), or a lone broadcaster credit."""
    return bool(src_pat().search(text)
                or SRC_WHOLE_PAT.fullmatch(text.strip()))

REAL_EMPTY_PAT = re.compile(r"^[\s.\u2026\-\u2013\u2014*,!?;:'\"()\[\]]*$")


def first_real_start(final):
    """Start (s) of the first final cue with real speech, else None. Not real: a credit line
    (sous-titr*, broadcaster), or an empty / punctuation-only residue."""
    for c in sorted(final, key=lambda c: c["start"]):
        t = " ".join((c.get("text") or "").split())
        if is_src_cue(t) or re.search(r"radio-canada", t, re.I) or not t or REAL_EMPTY_PAT.match(t):
            continue
        return round(float(c["start"]), 2)
    return None


def run(cmd, timeout, cwd=None, stage="", hb="",
        no_output_timeout=NO_OUTPUT_TIMEOUT, on_poll=None):
    """Run cmd with absolute timeout + no-output hang watchdog.

    stdout/stderr stream to temp logs (their mtime = activity signal); a
    poll loop kills the child on absolute timeout or on log silence >
    no_output_timeout (both surface as rc "timeout"; err names the cause).
    Prints `[hb] <ep> <stage> <elapsed>s` every HB_INTERVAL s when hb set.
    Transcribe-family stages pass no_output_timeout=None: transcribe_trial.py
    runs verbose=False with a single end-print, so silence is healthy there
    absolute caps bound
    them instead. Returns dict (same shape as v1/v2).
    """
    t0 = time.time()
    outs, errs = None, None
    try:
        of = tempfile.NamedTemporaryFile(prefix="ab_log_", suffix=".out",
                                         delete=False)
        ef = tempfile.NamedTemporaryFile(prefix="ab_log_", suffix=".err",
                                         delete=False)
        outs, errs = of.name, ef.name
        of.close()
        ef.close()
    except OSError as e:
        return {"rc": "spawn-fail", "wall": 0.0, "out": "", "err": str(e)[:500]}
    try:
        try:
            p = subprocess.Popen(
                cmd, stdout=open(outs, "w"), stderr=open(errs, "w"), cwd=cwd)
        except OSError as e:
            return {"rc": "spawn-fail", "wall": round(time.time() - t0, 1),
                    "out": "", "err": str(e)[:500]}
        last_out, last_hb = t0, t0
        outcome = None
        ret = None
        while True:
            ret = p.poll()
            now = time.time()
            if hb and now - last_hb >= HB_INTERVAL:
                print(f"[hb] {hb} {stage} {int(now - t0)}s", flush=True)
                last_hb = now
            if on_poll is not None:  # ladder: turn child progress into [ep]/[hb]
                on_poll(outs)
            try:
                m = max(os.path.getmtime(outs), os.path.getmtime(errs))
                if m > last_out:
                    last_out = m
            except OSError:
                pass
            if ret is not None:
                break
            if now - t0 >= timeout:
                outcome = f"killed after {timeout}s (per-stage cap)"
                p.kill()
                p.wait()
                break
            if (no_output_timeout
                    and now - last_out >= no_output_timeout):
                outcome = (f"hang: no child output for "
                           f"{int(now - last_out)}s (killed after "
                           f"{int(now - t0)}s)")
                p.kill()
                p.wait()
                break
            time.sleep(2)
        wall = round(time.time() - t0, 1)
        if on_poll is not None:
            on_poll(outs)  # last lines written before exit
        if outcome is not None:
            return {"rc": "timeout", "wall": wall, "out": "", "err": outcome}
        out = Path(outs).read_text(encoding="utf-8", errors="replace")[-2000:]
        err = Path(errs).read_text(encoding="utf-8", errors="replace")[-2000:]
        return {"rc": ret, "wall": wall, "out": out, "err": err}
    finally:
        for f in (outs, errs):
            try:
                os.unlink(f)
            except (OSError, TypeError):
                pass


def pid_live(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError):
        return False

def acquire_lock():
    """Single-GPU guard: refuse a 2nd instance (supervisor retries later).

    flock is the authority (auto-released on death, so no stale locks); the
    PID inside is only for the log message. Returns the held fh, or None when
    a live rival holds it (caller prints [lock] + exits 0).
    """
    OUTROOT.mkdir(parents=True, exist_ok=True)
    fh = open(LOCKFILE, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.seek(0)
        rival = (fh.read().strip() or "?").split()[0]
        print(f"[lock] rival run_ab_engine PID {rival} holds {LOCKFILE}; "
              f"refusing 2nd instance (single-GPU box). Exit 0, retry later.",
              flush=True)
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()

    def _release():
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass
        try:
            LOCKFILE.unlink()
        except OSError:
            pass
    atexit.register(_release)
    return fh

def startup_hygiene(outdir: Path):
    """v3 startup: stale-tmp cleanup, outdir writable check, rival warning."""
    tmpbase = Path(tempfile.gettempdir())
    try:
        boot = time.time() - time.monotonic()  # reboot kills all makers
    except OSError:
        boot = 0.0
    removed, kept = [], 0
    for d in sorted(tmpbase.glob("ab_*")):
        if not d.is_dir() or d.is_symlink():
            continue
        try:
            mt = d.stat().st_mtime
        except OSError:
            continue
        pid = None
        m = re.match(r"ab_(\d+)_", d.name)  # v3 PID-embedded tmp names
        if m:
            try:
                pid = int(m.group(1))
            except ValueError:
                pid = None
        stale = mt < boot or (pid is not None and not pid_live(pid))
        if stale:
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                removed.append(d.name)
            else:
                kept += 1
        else:
            kept += 1
    print(f"[hygiene] stale ab_* tmpdirs removed={len(removed)} kept={kept}",
          flush=True)
    for n in removed[:10]:
        print(f"[hygiene]   rm {n}", flush=True)
    # outdir must be writable (fail fast before any GPU burn)
    try:
        outdir.mkdir(parents=True, exist_ok=True)
        probe = outdir / ".writetest"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        sys.exit(f"ERROR: outdir not writable: {outdir} ({e})")


def manifest_upsert(outdir: Path, stem: str, status: str, wall=None,
                    cues=None, srcn=None, why="", attempts=0):
    """Incremental manifest: upsert ONE row immediately (flush, no fsync)."""
    mp = outdir / "manifest.csv"
    rows, order = {}, []
    if mp.is_file():
        try:
            with open(mp, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    k = r.get("stem")
                    if k and k not in rows:
                        order.append(k)
                    if k:
                        rows[k] = r
        except OSError:
            pass
    if stem not in rows:
        order.append(stem)
    rows[stem] = {"stem": stem, "status": status,
                  "wall_s": wall if wall is not None else "",
                  "cues_final": cues if cues is not None else "",
                  "src_count": srcn if srcn is not None else "",
                  "gate_why": why, "attempts": attempts,
                  "updated_ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        tmp = mp.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            for k in order:
                w.writerow({c: rows[k].get(c, "") for c in MANIFEST_FIELDS})
            f.flush()
        os.replace(tmp, mp)
    except OSError as e:
        print(f"[warn] manifest write failed: {e}", flush=True)


def resume_plan(outdir: Path, inputs):
    """Print resume plan counts (done/todo/quarantined)."""
    done, todo, quar = [], [], []
    for src in inputs:
        srt_p = outdir / f"{src.stem}.ab-engine.{L.current()['code']}.srt"
        js_p = outdir / f"{src.stem}.ab-engine.timings.json"
        skip_p = outdir / f"{src.stem}.ab-engine.skip"
        if skip_p.is_file():
            quar.append(src.stem)
        elif srt_p.is_file() and js_p.is_file():
            try:
                ok = json.loads(js_p.read_text()).get("status") == "ok"
            except (ValueError, OSError):
                ok = False
            (done if ok else todo).append(src.stem)
        else:
            todo.append(src.stem)
    print(f"[plan] done={len(done)} todo={len(todo)} "
          f"quarantined={len(quar)} total={len(inputs)}", flush=True)
    return done, todo, quar


def srt_time(s: float) -> str:
    ms = int(round(max(0.0, s) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def parse_srt(path):
    """Parse SRT, skipping header-comment blocks (lines starting with #)."""
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    cues = []
    for block in raw.strip().split("\n\n"):
        lines = [ln for ln in block.strip().split("\n")
                 if not ln.strip().startswith("#")]
        if len(lines) < 2 or "-->" not in lines[1]:
            continue
        try:
            idx = int(lines[0].strip())
        except ValueError:
            continue
        a, b = lines[1].split("-->")
        try:
            st, en = ts_to_s(a.strip()), ts_to_s(b.strip())
        except (ValueError, IndexError):
            continue
        cues.append({"i": idx, "start": st, "end": en,
                     "text": "\n".join(lines[2:])})
    return cues


def write_ab_srt(cues, path, header):
    with open(path, "w", encoding="utf-8") as f:
        for h in header:
            f.write(f"# {h}\n")
        f.write("\n")
        for n, c in enumerate(cues, 1):
            f.write(f"{n}\n{srt_time(c['start'])} --> "
                    f"{srt_time(c['end'])}\n{c['text'].strip()}\n\n")


def is_repeat_loop(text: str) -> bool:
    toks = re.findall(r"[^\W\d_]+", text.lower())
    if len(toks) < SONG_MIN_TOKENS:
        return False
    return max(toks.count(w) for w in set(toks)) / len(toks) > SONG_REP_RATIO


# A phrase repeated back to back this many times is a decoder loop ("c'est d'oublier, c'est
# d'oublier, ..." x40 at the end of a clip): keep ONE copy. is_repeat_loop only sees
# a single dominant token, so a 2-word loop (25 % per token) slipped through the fast path.
LOOP_MIN_REPEATS = {1: 5, 2: 4, 3: 4}  # n-gram size -> repeats; n >= 4 needs 3
LOOP_MAX_N = 8


def _loop_key(tok):
    return re.sub(r"[^\w]", "", tok.lower())


def collapse_loops(text: str) -> str:
    """Collapse back-to-back repeats of a 1..8-word phrase to one copy (see LOOP_MIN_REPEATS)."""
    toks = text.split()
    keys = [_loop_key(t) for t in toks]
    out, i = [], 0
    while i < len(toks):
        best = None
        for n in range(1, LOOP_MAX_N + 1):
            if not any(keys[i:i + n]):
                continue
            r = 1
            while i + (r + 1) * n <= len(keys) and keys[i + r * n:i + (r + 1) * n] == keys[i:i + n]:
                r += 1
            if r >= LOOP_MIN_REPEATS.get(n, 3) and (best is None or r * n > best[0] * best[1]):
                best = (r, n)
        if best:
            r, n = best
            out.extend(toks[i:i + n])
            i += r * n
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


CUE_LOOP_MIN_REPEATS = {1: 4, 2: 3}  # a run of cues repeating 1 (or 2 alternating) texts


def collapse_cue_loops(cues):
    """(cues, dropped): a decoder loop across cues ("C'est parti !" x20, or two lines
    alternating 3+ times) keeps its first period. Shouts repeated 2-3 times stay."""
    keys = [" ".join(_loop_key(t) for t in c["text"].split()) for c in cues]
    out, dropped, i = [], [], 0
    while i < len(cues):
        best = None
        for n, need in CUE_LOOP_MIN_REPEATS.items():
            if not keys[i]:
                continue
            r = 1
            while i + (r + 1) * n <= len(keys) and keys[i + r * n:i + (r + 1) * n] == keys[i:i + n]:
                r += 1
            if r >= need and (best is None or r * n > best[0] * best[1]):
                best = (r, n)
        if best:
            r, n = best
            out += cues[i:i + n]
            dropped += cues[i + n:i + r * n]
            i += r * n
        else:
            out.append(cues[i])
            i += 1
    return out, dropped


def cps(c) -> float:
    return len(c["text"].replace("\n", " ")) / max(0.01, c["end"] - c["start"])


def _nw(text):
    return len(re.findall(r"\w+", text))


def wrap_keep(c):
    """wrap_text, but never lose words: wrap_text truncates to 2 lines, so a
    cue that does not fit 2x42 is split in two (time shared by characters)."""
    t = " ".join(c["text"].split())
    w = t.split()
    wrapped = wrap_text(t)
    if len(w) < 2 or _nw(wrapped) >= _nw(t):
        return [dict(c, text=wrapped)]
    cut = t.rfind(" ", 0, len(t) // 2)
    if cut <= 0:
        cut = t.find(" ")
    a, b = t[:cut], t[cut + 1:]
    mid = c["start"] + (c["end"] - c["start"]) * len(a) / len(t)
    return (wrap_keep(dict(c, text=a, end=mid))
            + wrap_keep(dict(c, text=b, start=mid)))


def clean_cues(cues, stats, preserve_words=False, no_merge=False):
    """SRC-drop anywhere, loop-drop, dedup, fuzzy names, song-trim (repetition
    only), wrap 2x42, 1-7s splits, gap preserve, CPS<=20 via gap-stretch+trim.

    preserve_words (consensus mode; default False = old behaviour): never
    delete real words. Overlong cues are split instead of truncated by the
    2x42 wrap, and where the CPS limit would trim words the overflow moves to
    the front of the next cue (or stays when there is none). stats gains
    words_junk/words_dedup/words_song_trim (words dropped ON PURPOSE) so the
    caller can check words_in vs words_out.

    no_merge (consensus ladder, quality flag B): never fold one cue into its
    neighbour, so two speakers do not land in one cue. Identical neighbours
    are deduplicated only when they overlap in time, and CPS overflow is kept
    (a little fast) instead of carried into the next cue. Splits stay."""
    stats.update({"drop_src": 0, "drop_empty": 0, "drop_number": 0,
                  "drop_loop": 0, "loop_collapse": 0, "dedup": 0, "song_trim": 0,
                  "split7": 0, "cps_trim": 0})
    if preserve_words:
        stats.update({"words_junk": 0, "words_dedup": 0, "words_song_trim": 0,
                      "cps_carry": 0, "cps_over_kept": 0, "wrap_split": 0})
    junk = (lambda t: stats.__setitem__("words_junk", stats["words_junk"] + _nw(t))
            if preserve_words else None)
    kept = []
    for c in cues:
        t = " ".join(c["text"].split())
        if is_src_cue(t):
            stats["drop_src"] += 1
            junk(t)
            continue
        if (DOT_PAT.match(t.strip()) or EMPTY_PAT.match(t)
                or not t.strip()):
            stats["drop_empty"] += 1
            junk(t)
            continue
        if NUM_ONLY_PAT.match(t):
            stats["drop_number"] += 1
            junk(t)
            continue
        squeezed = collapse_loops(t)
        if squeezed != t:  # every mode: a decoder loop keeps one copy of its phrase
            stats["loop_collapse"] += 1
            if preserve_words:
                stats["words_song_trim"] += _nw(t) - _nw(squeezed)
            t = squeezed
        toks = t.split()
        if len(toks) >= 6 and len(set(toks)) == 1 or is_hallucination(t):
            stats["drop_loop"] += 1
            junk(t)
            continue
        c = dict(c, text=t)
        kept.append(c)
    kept, looped = collapse_cue_loops(kept)
    stats["loop_collapse"] += len(looped)
    if preserve_words:
        stats["words_song_trim"] += sum(_nw(c["text"]) for c in looped)
    # gap-aware dedup: collapse identical adjacent across <=1.0s silence
    ded = []
    for c in kept:
        if (ded and c["text"].strip().lower() == ded[-1]["text"].strip().lower()
                and c["start"] - ded[-1]["end"] <= (0.0 if no_merge else 1.0)):
            stats["dedup"] += 1
            if preserve_words:
                stats["words_dedup"] += _nw(c["text"])
            ded[-1]["end"] = max(ded[-1]["end"], c["end"])
        else:
            ded.append(c)
    # song trim (repetition-only: no duration rule)
    out = []
    for c in ded:
        t = c["text"]
        if is_repeat_loop(t):
            stats["song_trim"] += 1
            words = t.split()
            if preserve_words:
                stats["words_song_trim"] += _nw(" ".join(words[20:]))
            t = " ".join(words[:20])
            if len(t.split("\n")) == 1:
                pass
            c = dict(c, text=t, end=min(c["end"], c["start"] + SONG_CAP_S))
        out.append(dict(c, text=t))
    # wrap 2x42
    if preserve_words:
        wrapped = [p for c in out for p in wrap_keep(c)]
        stats["wrap_split"] += len(wrapped) - len(out)
        out = wrapped
    else:
        out = [dict(c, text=wrap_text(" ".join(c["text"].split()))) for c in out]
    # split >7s proportionally
    split = []
    for c in out:
        dur = c["end"] - c["start"]
        words = c["text"].split()
        if dur > MAX_DUR and len(words) > 1:
            n = max(2, int(dur / MAX_DUR + 0.999))
            per = len(words) / n
            stats["split7"] += n - 1
            for i in range(n):
                w = words[int(i * per): int((i + 1) * per)] or words[-1:]
                cs = c["start"] + dur * i / n
                ce = c["start"] + dur * (i + 1) / n
                piece = {"start": cs, "end": ce, "text": " ".join(w)}
                if preserve_words:
                    split.extend(wrap_keep(piece))
                else:
                    split.append(dict(piece, text=wrap_text(piece["text"])))
        else:
            if dur < MIN_DUR:
                c = dict(c, end=c["start"] + MIN_DUR)
            split.append(c)
    split.sort(key=lambda c: c["start"])
    # gap preserve: shrink prev end on overlap/violation
    for k in range(1, len(split)):
        if split[k]["start"] - split[k - 1]["end"] < MIN_GAP:
            pen = max(split[k - 1]["start"] + 0.4,
                      split[k]["start"] - MIN_GAP)
            split[k - 1]["end"] = min(split[k - 1]["end"], pen)
    # CPS<=20: stretch end into the following gap, else word-trim.
    # Start stays anchored to the audio; only the end may grow.
    for k, c in enumerate(split):
        if cps(c) <= MAX_CPS:
            continue
        next_st = split[k + 1]["start"] if k + 1 < len(split) else c["end"]
        hi = next_st - MIN_GAP
        if preserve_words:  # stretch only as far as the CPS limit needs, not across a whole gap
            hi = min(hi, c["start"] + len(c["text"].replace("\n", " ")) / MAX_CPS)
        if hi > c["end"]:
            c["end"] = hi
        if preserve_words and cps(c) <= MAX_CPS_KEEP:
            continue  # a little fast is readable; carrying would shift words
        if cps(c) > MAX_CPS and preserve_words:
            budget = int(MAX_CPS * max(0.01, c["end"] - c["start"]))
            words = c["text"].split()
            keep = list(words)
            while len(" ".join(keep)) > budget and len(keep) > 1:
                keep.pop()
            over = words[len(keep):]
            if over and k + 1 < len(split) and not no_merge:
                split[k + 1]["text"] = " ".join(over + split[k + 1]["text"].split())
                c["text"] = " ".join(keep)
                stats["cps_carry"] += 1
            else:
                stats["cps_over_kept"] += 1  # last cue: fast beats lost
        elif cps(c) > MAX_CPS:
            budget = int(MAX_CPS * max(0.01, c["end"] - c["start"]))
            words = c["text"].split()
            while len(" ".join(words)) > budget and len(words) > 1:
                words.pop()
            c["text"] = wrap_text(" ".join(words))
            stats["cps_trim"] += 1
    split.sort(key=lambda c: c["start"])
    if preserve_words:  # carried words can overfill a cue: re-wrap safely
        final = [p for c in split for p in wrap_keep(c)]
        stats["wrap_split"] += len(final) - len(split)
        return final
    return split


def extract_cmd(src, wav):
    """16 kHz mono wav from any media. ffmpeg when installed; else macOS afconvert (mp4/m4a/mov/mp3/wav...)."""
    if shutil.which("ffmpeg"):
        return ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1",
                "-ar", "16000", "-c:a", "pcm_s16le", str(wav)]
    if shutil.which("afconvert"):
        return ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(src), str(wav)]
    raise RuntimeError("no audio extractor: install ffmpeg (or use macOS afconvert-readable media)")


class SubprocessEngines:
    """Model calls for ladder.run_ladder: one subprocess per STAGE (one model
    load for every episode), progress read from its stdout."""

    HB_STAGE = {"turbo": "consensus_turbo", "ultra": "consensus_ultra", "vad": "consensus_ultra",
                "lv3p": "tiebreak", "turbop": "tiebreak"}
    STAGE_CAP = {"ultra": 900, "lv3p": 900, "turbop": 900}  # per episode

    def __init__(self, py, cap, work):
        self.py, self.cap, self.work = py, cap, Path(work)
        self.script = str(HERE / "consensus_engine.py")

    def extract(self, ep):
        wav = self.work / f"{abs(hash(ep.stem)) % 10**8}_16k.wav"
        stage_hb(ep.stem, "extract", ep.src)
        r = run(extract_cmd(ep.src, wav), 600, stage="extract", hb=ep.stem)
        if r["rc"] != 0 or not wav.is_file():
            raise RuntimeError(r["err"][-300:] or "audio extraction failed")
        return wav, CE.wav_duration(wav)

    def _batch(self, stage, jobs, read):
        """Run one batch worker; returns {id: {ok, secs, data|error}}."""
        outs = {}
        spec = []
        for j in jobs:
            out = self.work / f"{stage}_{abs(hash(j['id'])) % 10**8}.json"
            out.unlink(missing_ok=True)
            outs[j["id"]] = out
            spec.append({k: v for k, v in j.items() if k != "ep"} | {"out": str(out)})
        jf = self.work / f"{stage}.jobs.json"
        jf.write_text(json.dumps(spec, ensure_ascii=False))
        paths = {j["id"]: j["ep"].src for j in jobs}
        hb_stage = self.HB_STAGE[stage]
        st = {"pos": 0, "cur": None, "t_item": time.time(), "last_hb": 0.0, "secs": {}, "err": {}}

        def poll(path):
            try:
                with open(path, "rb") as f:
                    f.seek(st["pos"])
                    chunk = f.read()
            except OSError:
                return
            cut = chunk.rfind(b"\n") + 1
            st["pos"] += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                m = re.match(r"\[item\] (.+?) (start|done|error)\s*(.*)$", line)
                if not m:
                    continue
                sid, kind, rest = m.groups()
                if kind == "start":
                    st["cur"], st["t_item"] = sid, time.time()
                    print(f"[ep] {paths[sid]} (attempt 1)", flush=True)
                    print(f"[hb] {sid} {hb_stage} 0s", flush=True)
                    st["last_hb"] = time.time()
                elif kind == "done":
                    st["secs"][sid] = float(rest or 0)
                else:
                    st["err"][sid] = rest
            now = time.time()
            if st["cur"] and now - st["last_hb"] >= HB_INTERVAL:
                print(f"[hb] {st['cur']} {hb_stage} {int(now - st['t_item'])}s", flush=True)
                st["last_hb"] = now

        timeout = self.STAGE_CAP.get(stage, self.cap) * max(1, len(jobs)) if stage != "turbo" else self.cap * len(jobs)
        r = run([self.py, self.script, "batch", stage, str(jf)], timeout, stage=hb_stage,
                no_output_timeout=None, on_poll=poll)  # silent-by-construction; see run()
        res = {}
        for j in jobs:
            sid = j["id"]
            if outs[sid].is_file():
                res[sid] = {"ok": True, "secs": st["secs"].get(sid, 0.0),
                            "data": json.loads(outs[sid].read_text(encoding="utf-8"))}
            else:
                why = st["err"].get(sid) or (r["err"] if r["rc"] != 0 else "") or "no output written"
                res[sid] = {"ok": False, "error": str(why)[-300:]}
        return res

    def turbo(self, jobs):
        return self._batch("turbo", jobs, None)

    def ultra(self, jobs):
        return self._batch("ultra", jobs, None)

    def vad(self, jobs):
        return self._batch("vad", jobs, None)

    def tiebreak(self, key, repo, jobs):
        return self._batch(key, jobs, None)


def stage_hb(stem, stage, src):
    print(f"[ep] {src} (attempt 1)", flush=True)
    print(f"[hb] {stem} {stage} 0s", flush=True)


def generic_loaders(prime, stems):
    """run_ladder kwargs: the user's terms (`prime`, may be empty) are the only known names. No built-in names."""
    prime = prime or ""
    return {"lexicon_loader": lambda: PR.generic_lexicon(prime, stems),
            "rules_loader": lambda: ([], "generic")}


def process_ladder(inputs, outdir, passes, force, cap, py, retry_quarantined=False, flags=None,
                   vote=LD.DEFAULT_VOTE, decode=frozenset(), prime=""):
    """Run the pass ladder over `inputs` stage-major (one model load per stage
    for the whole list). Results are recorded exactly like the per-episode
    modes (timings.json, manifest.csv, [done]/[FAIL]/[quarantined])."""
    eps, skipped, counters = [], 0, {"ok": 0, "failed": 0, "quarantined": 0}
    quarantined_eps = []
    for src in inputs:
        stem = src.stem
        skip_p = outdir / f"{stem}.ab-engine.skip"
        if skip_p.is_file() and not retry_quarantined:
            print(f"[skip-quarantined] {src.name} "
                  f"({skip_p.name}; use --retry-quarantined to revive)")
            counters["quarantined"] += 1
            quarantined_eps.append(stem)
            continue
        eps.append(LD.Ep(stem, src, outdir))
    work = Path(tempfile.mkdtemp(prefix=f"ab_{os.getpid()}_ladder_"))
    try:
        results = LD.run_ladder(eps, passes, sys.modules[__name__],
                                SubprocessEngines(py, cap, work), force=force, flags=flags,
                                vote=vote, decode=decode,
                                **generic_loaders(prime, [e.stem for e in eps]))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for e in eps:
        meta = results[e.stem]
        if meta["status"] == "noop":
            continue
        record_result(e.src, outdir, meta, counters, quarantined_eps)
    return counters, quarantined_eps


def record_result(src, outdir, meta, counters, quarantined_eps, prev_attempts=None):
    """Write timings/manifest/skip and print [done]/[FAIL]/[quarantined] (shared by every mode)."""
    stem = src.stem
    js_p = outdir / f"{stem}.ab-engine.timings.json"
    skip_p = outdir / f"{stem}.ab-engine.skip"
    if prev_attempts is None:
        prev_attempts = 0
        if js_p.is_file():
            try:
                pj = json.loads(js_p.read_text())
                if pj.get("status") != "ok":
                    prev_attempts = int(pj.get("attempts", 1 if "fail_stage" in pj else 0))
            except (ValueError, OSError, TypeError):
                prev_attempts = 0
    if meta.get("status") == "ok":
        counters["ok"] += 1
        (outdir / js_p.name).write_text(json.dumps(meta, indent=1))
        c, w = meta["cues"], meta["wall_total"]
        print(f"[done] {stem}: wall={w}s cues: "
              f"A={c['A']} B={c['B']} final={c['final']} "
              f"SRC={c['final_src']} gate={meta['gate']['why']}", flush=True)
        if skip_p.is_file():
            try:  # revived via --retry-quarantined
                skip_p.unlink()
            except OSError:
                pass
        manifest_upsert(outdir, stem, "ok", wall=w, cues=c["final"],
                        srcn=c["final_src"], why=meta["gate"]["why"], attempts=0)
        return
    if meta.get("keep_output"):
        # a later pass failed but an accepted SRT exists: keep its ok timings
        # and never quarantine; the manifest + log say what happened
        counters["failed"] += 1
        print(f"[FAIL] {stem}: stage={meta.get('fail_stage')} attempt=1 "
              f"err={str(meta.get('error'))[-200:]} (previous output kept)", flush=True)
        return
    attempts = prev_attempts + (2 if meta.get("quarantine_now") else 1)
    rec = dict(meta, engine="ab-engine", input=str(src), attempts=attempts)
    try:  # failure timings (SRT absent -> resume retries it)
        (outdir / js_p.name).write_text(json.dumps(rec, indent=1))
    except OSError as e:
        print(f"[warn] could not write failure timings: {e}")
    if attempts >= QUARANTINE_AFTER_ATTEMPTS or meta.get("quarantine_now"):
        try:
            skip_p.write_text(json.dumps(
                {"stem": stem, "attempts": attempts,
                 "fail_stage": meta.get("fail_stage"),
                 "error": str(meta.get("error"))[-300:],
                 "reason": meta.get("quarantine_reason",
                                    f"{attempts} consecutive failures")}))
        except OSError as e:
            print(f"[warn] could not write quarantine skip: {e}")
        counters["quarantined"] += 1
        quarantined_eps.append(stem)
        print(f"[quarantined] {stem}: "
              f"stage={meta.get('fail_stage')} attempts={attempts} "
              f"err={str(meta.get('error'))[-200:]}", flush=True)
        manifest_upsert(outdir, stem, "quarantined", wall=meta.get("wall_total"),
                        why=str(meta.get("fail_stage") or ""), attempts=attempts)
    else:
        counters["failed"] += 1
        print(f"[FAIL] {stem}: stage={meta.get('fail_stage')} "
              f"attempt={attempts} "
              f"err={str(meta.get('error'))[-200:]}", flush=True)
        manifest_upsert(outdir, stem, "failed", wall=meta.get("wall_total"),
                        why=str(meta.get("fail_stage") or ""), attempts=attempts)


def collect_inputs(inp: str):
    p = Path(inp)
    if p.is_file():
        return [p]
    sys.exit(f"ERROR: --input not found: {inp}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="subgen pipeline: pass ladder (turbo, parakeet-ultra, tiebreak + word vote)")
    ap.add_argument("--input", action="append", required=True, help="media or wav file; repeatable")
    ap.add_argument("--language", default=L.DEFAULT, choices=L.codes(),
                    help="spoken language (default fr; en/es use the same pipeline, not benchmarked)")
    ap.add_argument("--passes", default="1,2,3", help="e.g. 1,2,3 (run 1..max, stage-major, resumable)")
    ap.add_argument("--force-pass", type=int, default=None, metavar="N",
                    help="redo pass N and later (caches ignored; SRT replaced only through the upgrade gate)")
    ap.add_argument("--quality-off", default="", metavar="FLAG[,FLAG]",
                    help="turn precision changes off (on by default): " + ", ".join(LD.QUALITY_DEFAULTS))
    ap.add_argument("--vote", choices=LD.VOTE_MODES, default=LD.DEFAULT_VOTE,
                    help="P3 vote: span = sentence-level; word = word-level parakeet+turbo vote; word-notb = no tiebreak "
                         "models; word-turbofb = undecided disputes go to turbo; word-turbofb-tb (default) = + tiebreak "
                         "over meaning disputes")
    ap.add_argument("--prime-file", default=None, metavar="PATH",
                    help="text file of names/terms/phrases (one per line or comma separated; may be empty). "
                         "The terms are the only known names; the first ones fill the short Whisper prompt")
    ap.add_argument("--decode", default="", metavar="KNOB[,KNOB]",
                    help="whisper decode knobs (off by default): " + ", ".join(sorted(LD.DECODE_KNOBS)))
    ap.add_argument("--print-config", action="store_true", help="print the resolved config and exit; no models run")
    ap.add_argument("--outdir", default=str(OUTROOT), help=f"output dir (must stay under {OUTROOT})")
    ap.add_argument("--retry-quarantined", action="store_true", help="retry inputs quarantined via .skip files")
    ap.add_argument("--full-ep-cap", type=int, default=1500, help="per-input timeout (s) for heavy stages")
    a = ap.parse_args(argv)

    L.use(a.language)  # model subprocesses inherit SUBGEN_LANGUAGE
    split = lambda v: [x.strip() for x in v.split(",") if x.strip()]  # noqa: E731
    try:
        flags = LD.quality_flags(split(a.quality_off))
        decode = LD.decode_knobs(split(a.decode))
        passes = sorted({int(x) for x in split(a.passes)})
    except ValueError as ex:
        sys.exit(f"ERROR: {ex}")
    if a.force_pass:
        passes = list(range(a.force_pass, LD.MAX_PASS + 1))
    if not passes or any(x < 1 or x > LD.MAX_PASS for x in passes):
        sys.exit(f"ERROR: passes must be 1..{LD.MAX_PASS}")
    if a.print_config:
        print(json.dumps({"language": a.language, "vote": a.vote, "quality": flags, "decode": sorted(decode)}, indent=2))
        return 0
    outdir = Path(a.outdir).resolve()
    if OUTROOT.resolve() not in (outdir, *outdir.parents):
        sys.exit(f"ERROR: --outdir must stay under {OUTROOT} (got {outdir})")
    inputs = [p for item in a.input for p in collect_inputs(item)]

    print(f"[env] python: {sys.executable}", flush=True)
    if acquire_lock() is None:
        return 0
    outdir.mkdir(parents=True, exist_ok=True)
    startup_hygiene(outdir)
    resume_plan(outdir, inputs)
    prime = Path(a.prime_file).read_text(encoding="utf-8") if a.prime_file else ""
    counters, qeps = process_ladder(inputs, outdir, passes, a.force_pass, a.full_ep_cap, sys.executable,
                                    a.retry_quarantined, flags, vote=a.vote, decode=decode, prime=prime)
    if qeps:
        print(f"[quarantined-list] {len(qeps)}: " + ", ".join(qeps), flush=True)
    print(f"[summary] ok={counters['ok']} failed={counters['failed']} "
          f"quarantined={counters['quarantined']} outdir={outdir}", flush=True)
    return 0 if not counters["failed"] and not counters["quarantined"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
