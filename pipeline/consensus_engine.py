#!/usr/bin/env python3
"""Consensus transcription engine (run_ab_engine.py --mode consensus).

Two fast engines transcribe the whole episode; only the places where they
disagree go to two slower, name-primed tiebreakers; a medoid vote picks the
text per disputed span. Ported from the models-bench scripts (run_conf.py,
fallback.py, postproc2.py, final_srt.py); measured on a 688.7 s episode:
turbo ~55 s, ultra ~85 s, tiebreak ~103 s for 26 spans (19 % of audio).

  pass1a  whisper-large-v3-turbo, fr, condition_on_previous_text=False,
          no prompt, unchunked (no VAD) -> segments + confidence fields
  pass1b  parakeet-ultra, greedy, chunk 120 s / overlap 15 s -> sentences
  disputes per turbo cue: word similarity vs ultra sentences whose midpoint
          is inside the cue (<0.8), or low confidence -> merge runs
          (gap <= 1 s) -> drop runs that agree once merged (>= 0.85)
  tiebreak large-v3 and turbo, each with a SHORT names prompt, on each span
          padded 2 s; segments whose midpoint is inside span +-0.3 s
  vote    candidates {turbo, ultra, lv3p, turbop}, loops rejected, highest
          mean similarity to the others wins, +0.01 toward lv3p
  merge   picked text replaces the turbo cue(s) of the span (one cue/span)

GPU passes run as subprocesses of the runner (this file's CLI) so the
runner's per-stage caps, hang watchdog and heartbeats apply. Everything
else is pure and imported by run_ab_engine.py.

No VAD anywhere: in the bench VAD chunking/gating lost real speech. Cues
past the audio end are hard-cut; non-Latin-script garbage (CJK/Cyrillic)
is dropped; credit lines and loops are dropped by the shared clean step.

Known limits: a span where both fast engines are wrong the same way is
never flagged; multi-speaker spans stay hard (pick accuracy 10/19 vs a
human on its disputed spans; best single engine 7/19).

CLI (run with mlx-venv python):
  consensus_engine.py turbo <wav> <out.json>
  consensus_engine.py ultra <wav> <out.json>
  consensus_engine.py tiebreak <wav> <spans.json> <out.json>
  consensus_engine.py batch turbo|ultra|vad|lv3p|turbop <jobs.json>   (ladder: one model load, many episodes)
"""
import difflib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import languages as L
import precision as P

TURBO_REPO = "mlx-community/whisper-large-v3-turbo"
ULTRA_REPO = "selcukkubur/parakeet-ultra-mlx"
LV3_REPO = "mlx-community/whisper-large-v3-mlx"
# SHORT on purpose: long prompts made the tiebreakers collapse. The prompt
# only conditions the first 30 s window, which is exactly the padded span.
NAMES_PROMPT = P.GENERIC_PROMPT  # French default (cache keys); names_prompt() follows the active language


def default_prompt():
    """Neutral prompt of the active language; the web UI replaces it with the user's priming terms."""
    return P.generic_prompt()
ULTRA_CHUNK_S, ULTRA_OVERLAP_S = 120.0, 15.0
PAD_S = 2.0            # tiebreak clip padding each side
INSIDE_S = 0.3         # tiebreak segment midpoint tolerance around the span
MERGE_GAP_S = 1.0      # flagged cues closer than this form one span
AGREE_MERGED = 0.85    # a merged run this similar to ultra is not disputed
TH = {"sim": 0.8, "lp": -0.7, "cr": 2.2, "ns": 0.5, "uc": 0.75}
CANDIDATES = ("turbo", "ultra", "lv3p", "turbop")
LV3P_BIAS = 0.01
GARBAGE_SCRIPT = re.compile(r"[Ѐ-ӿ぀-ヿ㐀-鿿가-힯]")
SAMPLE_RATE = 16000


# ---------------------------------------------------------------- name rules
# Generic mode has no built-in rules; callers may pass [(compiled regex, replacement)].

def fix_names(text, rules):
    """Apply the guarded name rules. Returns (text, number of rewrites)."""
    n = 0
    for rx, rep in rules:
        text, k = rx.subn(rep, text)
        n += k
    return text, n


# ---------------------------------------------------------------- similarity

def words(text, rules=()):
    """Accent/case-insensitive word list, after name fixes."""
    t = unicodedata.normalize("NFD", fix_names(text, rules)[0].lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9']+", t)


def sim(a, b, rules=()):
    wa, wb = words(a, rules), words(b, rules)
    if not wa and not wb:
        return 1.0
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def looping(text, rules=()):
    """6 identical consecutive words, or a 3-gram repeated 3 times."""
    w = words(text, rules)
    return (any(len(set(w[i:i + 6])) == 1 for i in range(len(w) - 5))
            or any(w[i:i + 3] == w[i + 3:i + 6] == w[i + 6:i + 9]
                   for i in range(len(w) - 8)))


# ---------------------------------------------------------------- disputes

def _mid(x):
    return (x["start"] + x["end"]) / 2


def ultra_text(ultra, s, e):
    return " ".join(u["text"] for u in ultra if s <= _mid(u) < e)


def ultra_conf(ultra, s, e):
    cs = [u["confidence"] for u in ultra if s <= _mid(u) < e]
    return min(cs) if cs else 1.0


def flag_reasons(row, th=TH):
    why = []
    if row["sim"] < th["sim"]:
        why.append("disagree")
    if row.get("avg_logprob", 0.0) < th["lp"]:
        why.append("lowlp")
    if row.get("compression_ratio", 0.0) > th["cr"]:
        why.append("cr")
    if (row.get("no_speech_prob", 0.0) > th["ns"]
            and row.get("avg_logprob", 0.0) < -0.5):
        why.append("nospeech")
    if row["ultra_conf"] < th["uc"]:
        why.append("ultra_lowconf")
    return why


def disputed_spans(turbo, ultra, duration, rules=()):
    """Runs of flagged turbo cues that still disagree with ultra once merged."""
    rows = []
    for t in turbo:
        if t["start"] >= duration:
            continue
        ut = ultra_text(ultra, t["start"], t["end"])
        row = dict(t, ultra=ut, ultra_conf=ultra_conf(ultra, t["start"], t["end"]),
                   sim=sim(t["text"], ut, rules))
        row["why"] = flag_reasons(row)
        rows.append(row)
    runs = []
    for r in (r for r in rows if r["why"]):
        if runs and r["start"] - runs[-1][-1]["end"] <= MERGE_GAP_S:
            runs[-1].append(r)
        else:
            runs.append([r])
    spans = []
    for run in runs:
        s0, e0 = run[0]["start"], run[-1]["end"]
        t = " ".join(r["text"].strip() for r in run)
        u = ultra_text(ultra, s0 - 0.5, e0 + 0.5)
        score = sim(t, u, rules)
        if score < AGREE_MERGED:
            spans.append({"start": s0, "end": e0, "turbo": t, "ultra": u,
                          "sim": round(score, 2), "n": len(run),
                          "why": sorted({w for r in run for w in r["why"]})})
    return spans


# ---------------------------------------------------------------- candidates

# Credit/outro lines a speech model hallucinates over music or silence. The
# shared clean step drops a WHOLE cue that mentions "sous-titr…", so one such
# line inside a 125-word pick used to empty the span (span 117-199).
CREDIT_ANY = re.compile(
    r"sous-titr\w*|amara\.org|radio-canada|soci[ée]t[ée] radio|"
    r"merci d.avoir regard[ée]\w*|\bst.? ?501\b|"
    r"(?:subtitles?|captions?) by|thanks for watching|subt[ií]tulos (?:realizados|por)|gracias por ver", re.I)
_CREDIT_LEAD = re.compile(
    r"^\W*sous-titr\w*(?:\s+(?:par|de|:)\s*)?(?:(?-i:[A-ZÀ-Ý])[\w'’-]*\s*){0,3}"
    r"|^\W*(?:amara\.org|merci d.avoir regard[ée]\w*|thanks for watching|gracias por ver\w*)[^.!?]*[.!?]?", re.I)
_CREDIT_TAIL = re.compile(
    r"[\s.!?…]*(?:sous-titr\w*|amara\.org|merci d.avoir regard[ée]\w*|thanks for watching|gracias por ver\w*|"
    r"soci[ée]t[ée] radio-canada)[^.!?]{0,60}[.!?]?\s*$", re.I)


def sanitize_candidate(text):
    """Candidate text fit to vote on, or "" to reject it: decoder garbage
    (CJK/Cyrillic/U+FFFD) and credit lines are refused; a credit line only at
    the edge is stripped and the rest kept."""
    t = " ".join((text or "").split())
    if not t or GARBAGE_SCRIPT.search(t) or "\ufffd" in t:
        return ""
    for _ in range(2):  # a credit line can sit at both edges
        t = _CREDIT_LEAD.sub("", t, count=1).strip()
        t = _CREDIT_TAIL.sub("", t, count=1).strip()
    if not t or CREDIT_ANY.search(t):
        return ""
    return t


def pick_text(span, pick=None):
    """The sanitised text of the picked candidate (what replaces the cue)."""
    return sanitize_candidate(span.get(pick or span.get("pick") or "turbo"))


# ---------------------------------------------------------------- vote

def vote(span, rules=()):
    """Medoid pick among sane, non-looping candidates; ties lean to lv3p."""
    clean = {k: sanitize_candidate(span.get(k)) for k in CANDIDATES}
    c = {k: t for k, t in clean.items() if t and not looping(t, rules)}
    if not c:
        return "turbo", {}
    score = {k: sum(sim(c[k], c[o], rules) for o in c if o != k) / max(1, len(c) - 1)
             for k in c}
    if "lv3p" in score:
        score["lv3p"] += LV3P_BIAS
    best = max(score, key=score.get)
    return best, {k: round(v, 2) for k, v in score.items()}


def merge(turbo, spans, duration, keep_slots=False):
    """Turbo cues with each disputed span replaced by its pick (one cue/span,
    or with keep_slots the pick cut back onto the span's turbo cue slots so
    two speakers turbo kept apart stay apart). A span picked "none" (one
    witness, tiebreakers disagree) leaves no cue. Cues past the audio end are
    dropped; ends are clamped to the duration."""
    out = []
    for t in turbo:
        if t["start"] >= duration:
            continue
        inside = [x for x in spans if x["start"] - 1e-6 <= t["start"]
                  and t["end"] <= x["end"] + 1e-6]
        if not inside:
            text = sanitize_candidate(t["text"])  # drops credit/garbage cues ("Radio-Canada", "Ж 집에")
            if text:
                out.append({"start": t["start"], "end": min(t["end"], duration),
                            "text": text, "source": "turbo"})
            continue
        x = inside[0]
        if t["start"] != x["start"] or x.get("pick") == "none":
            continue
        text = pick_text(x)
        if not text:  # every candidate was garbage/credit: keep what turbo heard
            text, src = sanitize_candidate(x.get("turbo")), "turbo"
        else:
            src = x["pick"]
        if not text:
            continue
        slots = [(c["start"], min(c["end"], duration), c["text"]) for c in turbo
                 if c["start"] < duration and x["start"] - 1e-6 <= c["start"] and c["end"] <= x["end"] + 1e-6]
        if keep_slots and len(slots) > 1:
            out.extend(dict(piece, source=src) for piece in P.split_by_slots(text, slots))
        else:
            out.append({"start": x["start"], "end": min(x["end"], duration),
                        "text": text, "source": src})
    return out


SPLIT_MAX_CHARS = 80   # wrap_text keeps 2 x 42 = 84 chars; stay under it
SPLIT_MAX_DUR = 7.0
SPLIT_MIN_CHARS = 20


def _pieces(text, limit):
    """Sentence, then clause, then word boundaries; every piece <= limit."""
    out = []
    for sent in re.split(r"(?<=[.!?…])\s+", text):
        for clause in re.split(r"(?<=[,;:])\s+", sent):
            if len(clause) <= limit:
                out.append(clause)
                continue
            cur = ""
            for w in clause.split():
                if cur and len(cur) + 1 + len(w) > limit:
                    out.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                out.append(cur)
    return out


def split_cue(cue, max_chars=SPLIT_MAX_CHARS, max_dur=SPLIT_MAX_DUR):
    """One long picked span -> several cues BEFORE the clean step. The shared
    clean step wraps a cue to 2 x 42 chars by truncating, then splits >7 s, so
    a 114-word span used to keep 16 words. Pieces break at sentence/clause
    boundaries; the span's time is shared by character count."""
    text = " ".join(cue["text"].split())
    dur = cue["end"] - cue["start"]
    if len(text) <= max_chars and dur <= max_dur:
        return [dict(cue, text=text)]
    limit = max(SPLIT_MIN_CHARS, min(max_chars, int(max_dur / max(dur, 0.01) * len(text))))
    packed, cur = [], ""
    for piece in _pieces(text, limit):
        if cur and len(cur) + 1 + len(piece) > limit:
            packed.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip()
    if cur:
        packed.append(cur)
    total, done, out = sum(len(p) for p in packed), 0, []
    for p in packed:
        a = cue["start"] + dur * done / total
        done += len(p)
        out.append(dict(cue, text=p, start=a, end=cue["start"] + dur * done / total))
    return out


def split_cues(cues):
    return [piece for c in cues for piece in split_cue(c)]


def count_words(text):
    return len(re.findall(r"\w+", text))


def drop_garbage(cues):
    """Non-Latin script in a French track is decoder garbage. (cues, dropped)."""
    kept = [c for c in cues if not GARBAGE_SCRIPT.search(c["text"])]
    return kept, len(cues) - len(kept)


def source_of(cue, spans):
    """Which engine the final cue's text came from (span pick or turbo)."""
    m = _mid(cue)
    for k, x in enumerate(spans):
        if x["start"] - 1e-6 <= m <= x["end"] + 1e-6:
            return x["pick"], k
    return "turbo", None


# ---------------------------------------------------------------- GPU passes

def wav_duration(wav):
    import wave
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def pass_turbo(wav, opts=None):
    """opts (ladder --decode): word_probs -> word_timestamps, each segment gets
    words [[start, end, word, probability]]; prompt + carry_prompt -> the prompt conditions
    EVERY 30 s window, not only the first; cond -> condition_on_previous_text=True."""
    import mlx_whisper
    opts = opts or {}
    kw = {"language": L.current()["whisper"], "condition_on_previous_text": bool(opts.get("cond")),
          "word_timestamps": bool(opts.get("word_probs"))}
    if opts.get("prompt"):
        kw["initial_prompt"] = opts["prompt"]
    if opts.get("temperature") is not None:  # a float = greedy, no temperature fallback
        kw["temperature"] = float(opts["temperature"])
    seed_sampler(opts.get("seed"))
    with carried_prompt(opts.get("prompt") if opts.get("carry_prompt") else None,
                        deadline_s=opts.get("deadline_s")):
        r = mlx_whisper.transcribe(str(wav), path_or_hf_repo=TURBO_REPO, **kw)
    keys = ("start", "end", "text", "avg_logprob", "no_speech_prob",
            "compression_ratio", "temperature")
    out = []
    for s in r["segments"]:
        seg = {k: s[k] for k in keys}
        if "words" in s:
            seg["words"] = [[round(w["start"], 3), round(w["end"], 3), w["word"],
                             round(float(w.get("probability", 0.0)), 4)] for w in s["words"]]
        out.append(seg)
    return out


def seed_sampler(seed):
    """Whisper's temperature fallback samples with mlx's global RNG; seeding it before a decode
    makes the fallback (which breaks repetition loops) reproducible. None: leave it random."""
    if seed is not None:
        import mlx.core as mx
        mx.random.seed(int(seed))


class DecodeTimeout(RuntimeError):
    """A prompted decode ran past its wall-clock budget (the caller falls back to plain turbo)."""


class carried_prompt:
    """mlx-whisper (0.4.x) feeds initial_prompt to the first window only and, with
    condition_on_previous_text=False, nothing after it. Inside this context a window whose
    prompt is empty gets `prompt` instead (DecodingOptions accepts a str prompt), so the
    names condition every window. prompt=None: no prompt patch.

    deadline_s: wall-clock watchdog. DecodingOptions is built for every window and every
    temperature retry, so checking the clock there stops a decode that loops (it raises
    DecodeTimeout within one window's decode time). None: no watchdog."""

    def __init__(self, prompt, deadline_s=None, clock=time.monotonic):
        self.prompt, self.deadline_s, self.clock = prompt, deadline_s, clock

    def __enter__(self):
        if not self.prompt and not self.deadline_s:
            return self
        import importlib
        T = importlib.import_module("mlx_whisper.transcribe")  # the package re-exports the function
        self.T, self.orig = T, T.DecodingOptions
        prompt, deadline_s, clock, orig = self.prompt, self.deadline_s, self.clock, self.orig
        t0 = clock()

        def options(*a, **kw):
            if deadline_s and clock() - t0 > deadline_s:
                raise DecodeTimeout(f"prompted decode over its {deadline_s}s budget")
            if prompt and not kw.get("prompt"):
                kw["prompt"] = prompt
            return orig(*a, **kw)
        T.DecodingOptions = options
        return self

    def __exit__(self, *exc):
        if hasattr(self, "T"):
            self.T.DecodingOptions = self.orig


def pass_ultra(wav):
    from parakeet_mlx import from_pretrained
    m = from_pretrained(ULTRA_REPO)
    r = m.transcribe(str(wav), chunk_duration=ULTRA_CHUNK_S,
                     overlap_duration=ULTRA_OVERLAP_S)
    return ultra_sentences(r)


def ultra_words(tokens):
    """Parakeet subword tokens -> [[start, end, word]]; a token that starts
    with a space opens a new word. Word onsets drive start snapping."""
    out = []
    for t in tokens:
        if not out or t.text.startswith(" "):
            out.append([round(t.start, 3), round(t.end, 3), t.text.strip()])
        else:
            out[-1][1], out[-1][2] = round(t.end, 3), out[-1][2] + t.text
    return [w for w in out if w[2]]


def ultra_sentences(r):
    return [{"start": s.start, "end": s.end, "text": s.text.strip(),
             "confidence": float(s.confidence), "words": ultra_words(s.tokens)}
            for s in r.sentences]


def pass_vad(wav):
    """Silero speech regions [[start, end]] in seconds (no merging). Used only
    as a GATE (with cross-engine agreement), never to chunk the audio."""
    import numpy as np
    import torch
    from mlx_whisper.audio import load_audio
    from silero_vad import get_speech_timestamps, load_silero_vad
    audio = torch.from_numpy(np.array(load_audio(str(wav)), dtype=np.float32))
    ts = get_speech_timestamps(audio, load_silero_vad(), return_seconds=True)
    return [[round(t["start"], 2), round(t["end"], 2)] for t in ts]


def tiebreak_span(audio, span, duration, repo, prompt=None, temperature=None, seed=None):
    """One model call on one padded span; segments whose midpoint is inside
    the span +-0.3 s. `audio` is the whole episode (float32, 16 kHz)."""
    import mlx_whisper
    s0, e0 = max(0.0, span["start"] - PAD_S), min(duration, span["end"] + PAD_S)
    clip = audio[int(s0 * SAMPLE_RATE):int(e0 * SAMPLE_RATE)]
    cap = min(224, int((e0 - s0) * 6) + 24)  # bounds runaway loops
    extra = {} if temperature is None else {"temperature": float(temperature)}  # float = greedy
    seed_sampler(seed)
    r = mlx_whisper.transcribe(clip, path_or_hf_repo=repo, language=L.current()["whisper"],
                               condition_on_previous_text=False,
                               initial_prompt=prompt or default_prompt(), sample_len=cap, **extra)
    inside = [g["text"].strip() for g in r["segments"]
              if span["start"] - INSIDE_S <= s0 + _mid(g) <= span["end"] + INSIDE_S]
    return " ".join(inside) if inside else r["text"].strip()


def pass_tiebreak(wav, spans, duration):
    """Single-episode tiebreak (large-v3 then turbo), each model loaded once.
    Adds lv3p/turbop (+ _s seconds) to each span."""
    from mlx_whisper.audio import load_audio
    audio = load_audio(str(wav))
    walls = {}
    for key, repo in (("lv3p", LV3_REPO), ("turbop", TURBO_REPO)):
        t_model = time.time()
        for x in spans:
            t0 = time.time()
            x[key] = tiebreak_span(audio, x, duration, repo)
            x[key + "_s"] = round(time.time() - t0, 1)
        walls[key] = round(time.time() - t_model, 1)
        print(f"{key} total {walls[key]}s", flush=True)
    return spans, walls


def span_key(x):
    return f"{x['start']:.3f}-{x['end']:.3f}"


def write_json_atomic(path, obj):
    import os
    tmp = f"{path}.tmp{os.getpid()}"
    Path(tmp).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


HARD_GRACE_S = 120  # past the cooperative deadline the worker exits (a decode stuck inside one window)


def _hard_backstop(item, deadline_s, grace=HARD_GRACE_S, exit_fn=os._exit):
    """Timer that ends the worker if one decode outlives deadline_s + grace even though the
    cooperative check (carried_prompt) never ran. None without a deadline."""
    if not deadline_s:
        return None
    import threading

    def fire():
        print(f"[item] {item} error WatchdogHang: no progress {deadline_s + grace}s, worker killed", flush=True)
        exit_fn(3)
    t = threading.Timer(deadline_s + grace, fire)
    t.daemon = True
    t.start()
    return t


def batch(stage, jobs):
    """Stage-major worker: ONE model load, many episodes. Progress protocol on
    stdout (the runner turns it into [ep]/[hb] lines):
      [item] <id> start | [item] <id> done <secs> | [item] <id> error <msg>
    stage: turbo | ultra | vad | lv3p | turbop. Each job writes its own `out` json."""
    t_load = time.time()
    model = None
    if stage == "ultra":
        from parakeet_mlx import from_pretrained
        model = from_pretrained(ULTRA_REPO)
    repo = {"turbo": TURBO_REPO, "turbop": TURBO_REPO, "lv3p": LV3_REPO}.get(stage)
    print(f"[load] {stage} {round(time.time() - t_load, 1)}s", flush=True)
    for j in jobs:
        print(f"[item] {j['id']} start", flush=True)
        t0 = time.time()
        backstop = _hard_backstop(j["id"], (j.get("opts") or {}).get("deadline_s"))
        try:
            if stage == "turbo":
                out = {"segments": pass_turbo(j["wav"], j.get("opts"))}
            elif stage == "ultra":
                r = model.transcribe(str(j["wav"]), chunk_duration=ULTRA_CHUNK_S,
                                     overlap_duration=ULTRA_OVERLAP_S)
                out = {"segments": ultra_sentences(r)}
            elif stage == "vad":
                out = {"speech": pass_vad(j["wav"])}
            else:
                from mlx_whisper.audio import load_audio
                audio = load_audio(str(j["wav"]))
                out = {span_key(x): tiebreak_span(audio, x, j["duration"], repo, j.get("prompt"), j.get("temperature"), j.get("seed"))
                       for x in j["spans"]}
            write_json_atomic(j["out"], out)
            print(f"[item] {j['id']} done {round(time.time() - t0, 1)}", flush=True)
        except Exception as e:  # noqa: BLE001 (one bad episode must not stop the batch)
            print(f"[item] {j['id']} error {type(e).__name__}: {e}"[:300].replace("\n", " "), flush=True)
        finally:
            if backstop:
                backstop.cancel()


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "turbo" and len(argv) == 3:
        segs = pass_turbo(argv[1])
        Path(argv[2]).write_text(json.dumps({"segments": segs}, ensure_ascii=False))
    elif cmd == "ultra" and len(argv) == 3:
        segs = pass_ultra(argv[1])
        Path(argv[2]).write_text(json.dumps({"segments": segs}, ensure_ascii=False))
    elif cmd == "tiebreak" and len(argv) == 4:
        spans = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        spans, walls = pass_tiebreak(argv[1], spans, wav_duration(argv[1]))
        Path(argv[3]).write_text(json.dumps({"spans": spans, "walls": walls},
                                            ensure_ascii=False))
    elif cmd == "batch" and len(argv) == 3:
        batch(argv[1], json.loads(Path(argv[2]).read_text(encoding="utf-8")))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
