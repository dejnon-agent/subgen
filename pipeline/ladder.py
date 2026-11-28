#!/usr/bin/env python3
"""Progressive pass ladder: improve each episode's SRT over time, stage-major.

  P1 turbo      whisper-large-v3-turbo (noCond, fr, no VAD) + cleanup -> usable SRT
  P2 disputes   + parakeet-ultra pass, disputed spans computed (cache only, SRT unchanged)
  P3 tiebreak   large-v3 + turbo (names prompt) on the disputes, vote, sanitise,
                split, cleanup -> better SRT
  (P4 haiku compile is a dashboard job; P5 human review is manual)

Per episode, in experiments/ab-engine/:
  <stem>.ab-engine.<lang>.srt      best accepted pass so far; replaced ATOMICALLY
                                   (tmp + os.replace) only through the upgrade gate
  <stem>.pass<N>.srt               output of pass N (also when the gate rejected
                                   it); the file a pass replaces is kept under
                                   the number of the pass that wrote it
                                   (pass0.srt = a pre-ladder file)
  <stem>.ab-engine.passes.json     manifest: ordered passes with timestamps, models
                                   + versions, wall per stage, words, cues, accepted + reason
  <stem>.ab-engine.cache/*.json    turbo / ultra / disputes / tiebreak intermediates
  <stem>.ab-engine.candidates.json written when P3 is accepted (feeds the haiku compile)

Cache: every file stores the key it was computed under (audio fingerprint =
mkv size + mtime + wav duration; model repo + HF revision + package version;
lexicon version; thresholds; content hashes of its inputs). A key mismatch is a
miss and the stage is recomputed; downstream keys include the upstream content
hash, so a new turbo run invalidates disputes and tiebreak by itself.

Crash safety: cache files and the manifest are written atomically and a pass is
recorded only when it completes, so a crash leaves the manifest consistent and
never a partial SRT. Re-running resumes from the caches.

Manual edits: the manifest records the sha256 of the last accepted output. If
the main SRT no longer matches it (a human edited it) the ladder never replaces
it: the pass output is saved as pass<N>.srt and recorded as
`manual_edit_detected`.

Stage-major: every model loads once per run (turbo for all episodes, then ultra
for all, then large-v3 for all, then turbo-with-prompt for all). `engines`
implements the model calls; tests pass fakes.
"""
import datetime
import hashlib
import importlib.metadata as md
import json
import os
import re
import time
from pathlib import Path

import consensus_engine as CE
import languages as L
import precision as P

LADDER_VERSION = 1
MAX_PASS = 3
LEXICON_VERSION = "generic"  # no built-in lexicon: the user's priming terms are the only names
PASS_ENGINE = {1: "turbo", 2: "turbo+ultra disputes", 3: "tiebreak+vote"}
# P3 vote: "span" = sentence-level medoid over disputed spans (CE.vote); "word" = word-level
# parakeet+turbo vote (wordvote.py) with the tiebreak re-decodes backing disputed words;
# "word-notb" = the word vote without running the tiebreak models;
# "word-turbofb" (A1) = "word" but undecided disputes go to turbo's words (parakeet's timings
#   kept) and turbo-only words need VAD speech; "word-turbofb-tb" (A2) = A1 + the large-v3
#   re-decode also over undecided disputes between two valid phrasings that differ in
#   meaning, and a tiebreak that backs neither side supplies its own valid words there
#   ('alécos' / 'animaux' -> large-v3 'haricots')
VOTE_MODES = ("span", "word", "word-notb", "word-turbofb", "word-turbofb-tb")
DEFAULT_VOTE = "word-turbofb-tb"   # T20 (the default); "span" = the old sentence-level vote
WORD_MODES = {  # mode -> (tiebreak, turbo fallback, extra tiebreak spans)
    "word": (True, False, False), "word-notb": (False, False, False),
    "word-turbofb": (True, True, False), "word-turbofb-tb": (True, True, True)}
# decode knobs (--decode NAME[,NAME]), all off by default (T20 uses none; T23 = prompt_all+seeded):
#   wordprob   turbo with word_timestamps; whisper word probabilities weigh the word vote
#   prompt_all after parakeet, turbo re-decodes the episode with the names prompt carried into
#              EVERY 30 s window; that pass replaces turbo for the disputes and the vote
#   cond       turbo with condition_on_previous_text=True
#   greedy_tb  the tiebreak re-decodes (large-v3, turbo) at temperature 0, no random fallback
#              resampling: the default tiebreak picks different words from run to run
#   seeded     prompted turbo and tiebreak decodes keep whisper's temperature fallback (it breaks
#              repetition loops that temperature 0 keeps) but reseed the sampler: reproducible
DECODE_KNOBS = ("wordprob", "prompt_all", "cond", "greedy_tb", "seeded")
# which pass a cache stage belongs to (--force-pass N ignores caches of passes >= N)
STAGE_PASS = {"turbo": 1, "turbo_prompt": 2, "turbo_wp": 3, "ultra": 2, "vad": 2, "disputes": 2, "tb_lv3p": 3, "tb_turbop": 3}

# upgrade gate
WORD_LOSS_MAX = 0.02    # more non-junk words lost than this = reject
PREV_WORDS_MIN = 0.75   # vs the previous LADDER output (it has no loops left)
MAX_CUE_DUR = 10.0      # clean_cues stretches an end into the following gap
MAX_CUE_CHARS = 86      # 2 x 42 + the line break
MAX_CPS_HARD = 30.0
MAX_FAST_SHARE = 0.10   # share of cues above MAX_CPS_HARD
TIDY_OVER_S = 7.0       # cues longer than this are cut back to ~10 chars/s + 1 s
OVERLAP_TOL = 0.3       # clean_cues' MIN_DUR extension leaves ~0.1 s overlaps; more is a bug

# precision changes (precision.py), each on by default; --quality-off NAME[,NAME] turns one off
QUALITY_DEFAULTS = {
    "two_witness": True,      # A: drop cues only turbo heard where the VAD hears no speech
    "no_merge": True,         # B: never merge neighbouring cues (spans keep turbo's cue slots)
    "snap_starts": True,      # C: cue start -> first parakeet word onset - 0.1 s
    "episode_lexicon": True,  # D: per-episode names in the tiebreak prompt + sound-alike fixes
}


def default_config():
    """The config a bare run uses (T20): word-turbofb-tb vote, all quality flags on, no decode knobs.
    unify_repeats and multi-word names are part of wordvote and always on."""
    return {"vote": DEFAULT_VOTE, "quality": quality_flags(), "decode": sorted(decode_knobs())}


def quality_flags(off=()):
    unknown = set(off) - set(QUALITY_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown quality flag(s): {', '.join(sorted(unknown))}")
    return {k: k not in off for k in QUALITY_DEFAULTS}


# ---------------------------------------------------------------- utilities

def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def pkg_version(name):
    try:
        return md.version(name)
    except Exception:  # noqa: BLE001 (not installed in tests)
        return None


def model_rev(repo):
    """HF snapshot commit of the cached model, or None."""
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    ref = root / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    try:
        return ref.read_text().strip()
    except OSError:
        return None


def content_hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def jsonable(key):
    return json.loads(json.dumps(key))


# ---------------------------------------------------------------- cache

class Cache:
    """<stem>.ab-engine.cache/<name>.json = {"key": ..., "data": ...}."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def get(self, name, key):
        try:
            obj = json.loads((self.dir / f"{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return obj["data"] if obj.get("key") == jsonable(key) else None

    def put(self, name, key, data):
        self.dir.mkdir(parents=True, exist_ok=True)
        atomic_write(self.dir / f"{name}.json",
                     json.dumps({"key": jsonable(key), "data": data}, ensure_ascii=False))

    def path(self, name):
        return self.dir / f"{name}.json"


def decode_knobs(names=()):
    unknown = set(names) - set(DECODE_KNOBS)
    if unknown:
        raise ValueError(f"unknown decode knob(s): {', '.join(sorted(unknown))}")
    return frozenset(names)


PROMPT_TEMPERATURE = 0.0   # prompted decode is greedy: no random temperature-fallback resampling
DECODE_SEED = 0            # `seeded`: fallback kept, sampler seeded before every decode
PROMPT_BUDGET_FRAC = 0.55  # wall-clock budget of a prompted decode, as a share of the audio
PROMPT_BUDGET_MIN_S = 240


def prompt_budget_s(duration):
    """~6 min for an 11 min episode; past it the prompted decode is abandoned for plain turbo."""
    return int(max(PROMPT_BUDGET_MIN_S, PROMPT_BUDGET_FRAC * (duration or 0)))


def turbo_opts(decode, prompt=None, duration=None):
    """Batch-job options for a turbo decode under the decode knobs (word_probs only for the
    wordprob side-car: word_timestamps changes whisper's windows and worsens the text).
    A prompted decode is deterministic (temperature 0, no fallback) and has a time budget."""
    o = {"word_probs": "wordprob" in decode, "cond": "cond" in decode}
    if prompt:
        o.update(prompt=prompt, carry_prompt=True, deadline_s=prompt_budget_s(duration))
        o.update(seed=DECODE_SEED) if "seeded" in decode else o.update(temperature=PROMPT_TEMPERATURE)
    return o


def key_turbo(fp, decode=frozenset(), prompt=None):
    o = turbo_opts(decode, prompt)
    params = "fr," + ("cond" if o["cond"] else "noCond") + ("," + ("prompt-every-window," + ("seed0" if o.get("seed") is not None else "t0")) if prompt else ",noPrompt") \
        + ",unchunked" + (",wordprobs" if o["word_probs"] else "")
    k = {"fp": fp, "repo": CE.TURBO_REPO, "rev": model_rev(CE.TURBO_REPO),
         "pkg": pkg_version("mlx-whisper"), "params": params, "v": 1}
    if prompt:
        k["prompt"] = prompt
    if L.current()["code"] != "fr":
        k["lang"] = L.current()["code"]  # fr keys unchanged: old caches stay valid
    return k


def key_ultra(fp):
    return {"fp": fp, "repo": CE.ULTRA_REPO, "rev": model_rev(CE.ULTRA_REPO),
            "pkg": pkg_version("parakeet-mlx"), "chunk": [CE.ULTRA_CHUNK_S, CE.ULTRA_OVERLAP_S], "v": 2}  # v2: + word timestamps


def key_vad(fp):
    return {"fp": fp, "pkg": pkg_version("silero-vad"), "v": 1}


def key_disputes(turbo_h, ultra_h, lexicon_version):
    """turbo_h hashes the turbo cues AFTER the two-witness gate, so the gate's
    VAD map and thresholds are part of the key."""
    return {"turbo": turbo_h, "ultra": ultra_h, "lexicon": lexicon_version, "th": CE.TH,
            "merge": [CE.MERGE_GAP_S, CE.AGREE_MERGED], "v": 1}


def tiebreak_det(decode):
    """Reproducibility settings the tiebreak jobs carry under the decode knobs."""
    if "seeded" in decode:
        return {"seed": DECODE_SEED}
    return {"temperature": PROMPT_TEMPERATURE} if "greedy_tb" in decode else {}


def key_tiebreak(fp, repo, prompt=None, det=None):
    k = {"fp": fp, "repo": repo, "rev": model_rev(repo), "pkg": pkg_version("mlx-whisper"),
         "prompt": prompt, "pad": CE.PAD_S, "inside": CE.INSIDE_S, "v": 1}
    if L.current()["code"] != "fr":
        k["lang"] = L.current()["code"]
    return {**k, **(det or {})}  # default key unchanged: old caches stay valid


def span_key(x):
    return f"{x['start']:.3f}-{x['end']:.3f}"


# ---------------------------------------------------------------- manifest

class Manifest:
    """<stem>.ab-engine.passes.json. One entry per pass number, in pass order."""

    def __init__(self, path, stem):
        self.path = Path(path)
        self.data = {"version": LADDER_VERSION, "stem": stem, "audio": None,
                     "current_sha256": None, "current_pass": 0, "adopted": None, "passes": []}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("passes"), list):
                self.data.update(raw)
        except (OSError, ValueError):
            pass

    def entry(self, p):
        return next((e for e in self.data["passes"] if e.get("pass") == p), None)

    def done(self, p):
        e = self.entry(p)
        return bool(e and e.get("accepted"))

    def level(self):
        """Pass level of the SRT on disk: 3 if P3 was accepted, else 2/1 (P2 only counts on top of a P1
        or an adopted file), else the adopted legacy level, else 0."""
        level = (self.data.get("adopted") or {}).get("level", 0)
        if self.done(1):
            level = max(level, 1)
        if self.done(2) and level >= 1:  # P2 changes no SRT: it needs one to exist
            level = max(level, 2)
        if self.done(3):
            level = 3
        return level

    def record(self, entry):
        self.data["passes"] = sorted([e for e in self.data["passes"] if e.get("pass") != entry["pass"]] + [entry],
                                     key=lambda e: e["pass"])
        self.save()

    def save(self):
        atomic_write(self.path, json.dumps(self.data, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- build + gate

def build_cues(R, turbo, spans, duration, rules, opts=None):
    """Turbo segments (+ voted spans) -> final cues. Same path for every pass,
    so P1 is exactly P3 with no disputed spans. opts (all optional):
    no_merge (B), words = parakeet word onsets to snap starts to (C),
    names = sound-alike table + common = words seen lowercase (D)."""
    opts = opts or {}
    merged = CE.merge(turbo, spans, duration, keep_slots=opts.get("no_merge", False))
    merged, garbage = CE.drop_garbage(merged)
    extra, sounds = 0, []
    for c in merged:  # name rules first, so words_in is counted after them
        c["text"], k = CE.fix_names(c["text"], rules)
        extra += k
        if opts.get("names"):
            c["text"], f = P.fix_soundalikes(c["text"], opts["names"], opts.get("common", ()),
                                             opts.get("protected", ()), opts.get("titles", ()))
            sounds += f
    merged = CE.split_cues(merged)  # long spans -> several cues BEFORE the clean step
    cstats = {}
    final = R.clean_cues([dict(c) for c in merged], cstats, preserve_words=True,
                         no_merge=opts.get("no_merge", False))
    final = [c for c in final if c["start"] < duration]
    for c in final:
        c["end"] = min(c["end"], duration)
        if c["end"] - c["start"] > TIDY_OVER_S:  # one word spanning silence: show it at reading speed
            n = len(c["text"].replace("\n", " "))
            c["end"] = min(c["end"], c["start"] + min(TIDY_OVER_S, max(1.5, n / 10.0 + 1.0)))
    if opts.get("words"):
        final, cstats["snap"] = P.snap_starts(final, opts["words"])
    w_in = sum(CE.count_words(c["text"]) for c in merged)
    expected = w_in - (cstats["words_junk"] + cstats["words_dedup"] + cstats["words_song_trim"])
    w_out = sum(CE.count_words(c["text"]) for c in final)
    lost = max(0, expected - w_out)
    words = {"in": w_in, "expected_out": expected, "out": w_out, "lost": lost,
             "lost_pct": round(100.0 * lost / max(1, expected), 2),
             "junk_dropped": cstats["words_junk"], "dedup": cstats["words_dedup"],
             "song_trim": cstats["words_song_trim"]}
    cstats.update({"drop_garbage_script": garbage, "name_rule_fixes": extra,
                   "soundalike_fixes": [f"{a}->{b}" for a, b in sounds]})
    return final, merged, cstats, words


def gate(cues, words, prev_words=None):
    """Upgrade gate. (accepted, reason, metrics). prev_words = words of the
    previous ladder output (None for a pre-ladder file, which may hold loops)."""
    reasons = []
    if not cues:
        return False, "empty: no cues", {}
    if words["lost"] > WORD_LOSS_MAX * max(1, words["expected_out"]):
        reasons.append(f"word_loss {words['lost']}/{words['expected_out']} ({words['lost_pct']}%)")
    bad = [c for c in cues if CE.GARBAGE_SCRIPT.search(c["text"]) or CE.CREDIT_ANY.search(c["text"])
           or "�" in c["text"]]
    if bad:
        reasons.append(f"garbage_or_credit_lines {len(bad)}")
    prev_end = None
    disorder = overlap = 0
    for c in cues:
        if c["end"] <= c["start"]:
            disorder += 1
        if prev_end is not None and c["start"] < prev_end - OVERLAP_TOL:
            overlap += 1
        prev_end = c["end"]
    if disorder or overlap:
        reasons.append(f"structure: {disorder} non-positive, {overlap} overlapping cues")
    long_dur = sum(1 for c in cues if c["end"] - c["start"] > MAX_CUE_DUR)
    long_txt = sum(1 for c in cues if len(c["text"].replace("\n", " ")) > MAX_CUE_CHARS)
    fast = sum(1 for c in cues if len(c["text"].replace("\n", " ")) / max(0.01, c["end"] - c["start"]) > MAX_CPS_HARD)
    if long_dur or long_txt:
        reasons.append(f"structure: {long_dur} cues > {MAX_CUE_DUR:g}s, {long_txt} cues > {MAX_CUE_CHARS} chars")
    if fast > MAX_FAST_SHARE * len(cues):
        reasons.append(f"cps: {fast}/{len(cues)} cues above {MAX_CPS_HARD:g} chars/s")
    if prev_words and words["out"] < PREV_WORDS_MIN * prev_words:
        reasons.append(f"word_regression {words['out']} < {PREV_WORDS_MIN:g} x {prev_words}")
    metrics = {"cues": len(cues), "words": words["out"], "fast_cues": fast}
    return (not reasons), ("; ".join(reasons) or "ok"), metrics


# ---------------------------------------------------------------- episode state

class Ep:
    def __init__(self, stem, src, outdir):
        self.stem, self.src, self.outdir = stem, Path(src), Path(outdir)
        self.main = self.outdir / f"{stem}.ab-engine.{L.current()['code']}.srt"
        self.cache = Cache(self.outdir / f"{stem}.ab-engine.cache")
        self.manifest = Manifest(self.outdir / f"{stem}.ab-engine.passes.json", stem)
        self.wav = None
        self.duration = None
        self.fp = None
        self.walls = {}
        self.todo = []
        self.err = None          # (stage, message)
        self.turbo = self.ultra = self.spans = None
        self.passes_run = []     # entries recorded in this run
        self.started = {}

    def fail(self, stage, msg):
        if self.err is None:
            self.err = (stage, str(msg)[-300:])

    def pass_path(self, p):
        return self.outdir / f"{self.stem}.pass{p}.srt"


def adopt_legacy(e, R):
    """A pre-ladder SRT without a manifest becomes the starting point. Its level
    protects better engines from being replaced by a lower pass."""
    if e.manifest.data.get("adopted") or e.manifest.data["passes"] or not e.main.is_file():
        return
    mode = None
    try:
        mode = json.loads((e.outdir / f"{e.stem}.ab-engine.timings.json").read_text()).get("mode")
    except (OSError, ValueError):
        pass
    level = 1 if mode == "fast" else 3  # consensus / ab (or unknown) are not downgraded
    e.manifest.data["adopted"] = {"level": level, "mode": mode or "ab", "sha256": sha256_file(e.main),
                                  "adopted_at": now_iso()}
    e.manifest.data["current_sha256"] = e.manifest.data["adopted"]["sha256"]


# ---------------------------------------------------------------- the ladder

def run_ladder(eps, passes, R, engines, force=None, log=print, rules_loader=None, flags=None,
               lexicon_loader=None, vote=DEFAULT_VOTE, spell=None, decode=frozenset()):
    """Run the requested passes over `eps` stage-major. Returns {stem: result}.
    result = {"status": "ok"|"noop"|"failed", ...}. Gate rejections are not failures.
    flags: QUALITY_DEFAULTS overrides (precision changes A-D). vote: one of VOTE_MODES (default T20 = word-turbofb-tb).
    spell: callable(words) -> {word: bool} French validity (default: spellcheck: macOS spellchecker when available,
    else {} = both-engines vocabulary only).
    rules_loader / lexicon_loader: generic mode inputs (see run_ab_engine.generic_loaders); default = no names.
    decode: DECODE_KNOBS turned on (decode_knobs())."""
    decode = decode_knobs(decode)
    if vote not in VOTE_MODES:
        raise ValueError(f"unknown vote mode {vote!r}")
    wanted = list(range(1, max(passes) + 1))
    rules, lex_version = (rules_loader or (lambda: ([], LEXICON_VERSION)))()
    fl = dict(QUALITY_DEFAULTS, **(flags or {}))
    lex = (lexicon_loader or (lambda: {}))() if fl["episode_lexicon"] else {}
    forced = lambda stage, e=None: force is not None and STAGE_PASS[stage] >= force  # noqa: E731
    active = []
    for e in eps:
        adopt_legacy(e, R)
        if force is not None and (e.manifest.data.get("adopted") or {}).get("level", 0) >= force:
            e.manifest.data["adopted"]["level"] = force - 1
        adopted = (e.manifest.data.get("adopted") or {}).get("level", 0)
        # a pass is satisfied when accepted, covered by an adopted file, or superseded by an accepted P3;
        # a lower pass never re-runs over a higher one (that would downgrade the SRT) unless forced
        satisfied = lambda p: (e.manifest.done(p) or p <= adopted  # noqa: E731
                               or (p < 3 and e.manifest.done(3)))
        e.todo = [p for p in wanted if (force is not None and p >= force) or not satisfied(p)]
        if e.todo:
            active.append(e)
        else:
            log(f"[skip-done] {e.stem}: passes {wanted} already at level {e.manifest.level()}")

    t_run = time.time()
    # ---- prepare: wav + audio fingerprint
    for e in active:
        t0 = time.time()
        try:
            e.wav, e.duration = engines.extract(e)
            st = e.src.stat()
            e.fp = f"{st.st_size}:{int(st.st_mtime)}:{e.duration:.1f}"
        except Exception as ex:  # noqa: BLE001
            e.fail("extract", ex)
        e.walls["extract"] = round(time.time() - t0, 1)
    live = lambda: [e for e in active if e.err is None]  # noqa: E731

    # ---- turbo (every pass needs it)
    plain = decode - {"wordprob"}
    kturbo = lambda e: key_turbo(e.fp, plain)  # noqa: E731
    need = [e for e in live() if forced("turbo") or e.cache.get("turbo", kturbo(e)) is None]
    if need:
        res = engines.turbo([{"id": e.stem, "wav": str(e.wav), "ep": e, "opts": turbo_opts(plain)} for e in need])
        for e in need:
            r = res.get(e.stem)
            if not r or not r.get("ok"):
                e.fail("consensus_turbo", (r or {}).get("error", "turbo produced no output"))
                continue
            e.walls["consensus_turbo"] = r["secs"]
            e.cache.put("turbo", kturbo(e), r["data"])
    for e in live():
        e.decode = decode
        e.turbo = e.cache.get("turbo", kturbo(e))
        e.started.setdefault(1, now_iso())
        e.fl = fl
        e.base_lex = P.show_lexicon(lex, e.src) if lex else lex  # global list + the matching show's
        e.rules = rules + P.show_rules(e.base_lex or {})
        e.lex_version = P.lexicon_tag(lex_version, e.base_lex or {})
        e.base_prompt = ((e.base_lex or {}).get("show") or {}).get("names_prompt") or CE.default_prompt()
        e.lex = P.episode_lexicon(e.stem, _text(e.turbo), "", e.base_lex) if lex else None

    # ---- P1: turbo only -> usable SRT right away
    for e in live():
        if 1 in e.todo:
            _build_and_commit(e, 1, R, [], e.rules, e.lex_version, force, log)

    # ---- ultra (P2/P3)
    if max(passes) >= 2:
        need = [e for e in live() if any(p >= 2 for p in e.todo)
                and (forced("ultra") or e.cache.get("ultra", key_ultra(e.fp)) is None)]
        if need:
            res = engines.ultra([{"id": e.stem, "wav": str(e.wav), "ep": e} for e in need])
            for e in need:
                r = res.get(e.stem)
                if not r or not r.get("ok"):
                    e.fail("consensus_ultra", (r or {}).get("error", "ultra produced no output"))
                    continue
                e.walls["consensus_ultra"] = r["secs"]
                e.cache.put("ultra", key_ultra(e.fp), r["data"])
        for e in live():
            if any(p >= 2 for p in e.todo):
                e.ultra = e.cache.get("ultra", key_ultra(e.fp))

        # ---- vad: speech map for the two-witness gate (A). Optional: an engine
        # without .vad, or a failed vad, only means nothing is dropped.
        if fl["two_witness"] and hasattr(engines, "vad"):
            need = [e for e in live() if any(p >= 2 for p in e.todo)
                    and (forced("vad") or e.cache.get("vad", key_vad(e.fp)) is None)]
            if need:
                res = engines.vad([{"id": e.stem, "wav": str(e.wav), "ep": e} for e in need])
                for e in need:
                    r = res.get(e.stem)
                    if r and r.get("ok"):
                        e.cache.put("vad", key_vad(e.fp), r["data"])
                    else:
                        log(f"[warn] {e.stem}: vad failed ({(r or {}).get('error')}); two-witness gate drops nothing")
        for e in live():
            if any(p >= 2 for p in e.todo):
                e.vad = ((e.cache.get("vad", key_vad(e.fp)) or {}).get("speech")
                         if fl["two_witness"] else None)
                e.uwords = P.all_words(e.ultra["segments"])
                if lex:
                    e.lex = P.episode_lexicon(e.stem, _text(e.turbo), _text(e.ultra), e.base_lex)
        if "prompt_all" in decode:
            _turbo_prompted(engines, [e for e in live() if any(p >= 2 for p in e.todo)], plain, forced, log)
        if "wordprob" in decode:
            _turbo_wordprobs(engines, [e for e in live() if 3 in e.todo], decode, forced, log)

        # ---- P2: disputes (CPU, cached). No SRT change.
        for e in live():
            if not any(p >= 2 for p in e.todo):
                continue
            t0 = time.time()
            e.turbo_kept, e.dropped = P.presence_gate(e.turbo["segments"], e.uwords, e.vad)
            kd = key_disputes(content_hash({"segments": e.turbo_kept}) if e.dropped else content_hash(e.turbo),
                              content_hash(e.ultra), e.lex_version)
            spans = None if forced("disputes") else e.cache.get("disputes", kd)
            if spans is None:
                spans = CE.disputed_spans(e.turbo_kept, e.ultra["segments"], e.duration, e.rules)
                e.cache.put("disputes", kd, spans)
            if fl["two_witness"]:
                P.mark_presence(spans, e.uwords)
            e.spans = spans
            e.walls["disputes"] = round(time.time() - t0, 1)
            if 2 in e.todo:
                _record(e, 2, R, accepted=True, reason=f"cache only: {len(spans)} disputed spans, SRT unchanged",
                        words=None, cues=None, sha=None, force=force, log=log,
                        extra={"disputed_spans": len(spans),
                               "disputed_s": round(sum(x["end"] - x["start"] for x in spans), 1),
                               **_quality_extra(e)})

    # ---- tiebreak: one model at a time across ALL episodes (P3)
    if max(passes) >= 3:
        wm = WORD_MODES.get(vote)
        tb_models = ((("lv3p", CE.LV3_REPO),) if wm[0] else ()) if wm else \
            (("lv3p", CE.LV3_REPO), ("turbop", CE.TURBO_REPO))
        for e in live():
            if 3 in e.todo and e.spans is not None:
                e.prompt = P.names_prompt(e.base_prompt, e.lex) if e.lex else e.base_prompt
        for key, repo in tb_models:
            _tiebreak(engines, live(), key, repo, lambda e: e.spans, forced)
            if wm and wm[2]:  # A2: a second round over the undecided disputes the first left
                for e in live():
                    if 3 in e.todo and e.spans is not None:
                        t0 = time.time()
                        e.tb_extra = _extra_tb_spans(e, spell, key)
                        e.walls["tb_spans"] = round(time.time() - t0, 1)
                        log(f"[word-vote] {e.stem}: {len(e.tb_extra)} extra tiebreak spans "
                            f"({sum(x['end'] - x['start'] for x in e.tb_extra):.1f}s)")
                _tiebreak(engines, live(), key, repo, lambda e: getattr(e, "tb_extra", []), forced, keep=True)

        # ---- P3: vote, sanitise, split, clean, gate
        for e in live():
            if 3 not in e.todo:
                continue
            if vote != "span":
                _word_vote(e, spell, log, vote)
                _build_and_commit(e, 3, R, [], e.rules, e.lex_version, force, log)
                continue
            spans = [dict(x) for x in e.spans]
            for x in spans:
                k = span_key(x)
                x["lv3p"] = e.tb.get("lv3p", {}).get(k, "")
                x["turbop"] = e.tb.get("turbop", {}).get(k, "")
                x["pick"], x["scores"] = CE.vote(x, e.rules)
                cands = {k: CE.sanitize_candidate(x.get(k)) for k in CE.CANDIDATES}
                if x.get("presence") and not P.tiebreak_agrees(cands, lambda a, b: CE.sim(a, b, e.rules)):
                    x["pick"] = "none"  # A: one witness and the tiebreakers do not agree -> no cue
            _build_and_commit(e, 3, R, spans, e.rules, e.lex_version, force, log)

    return {e.stem: _finalize(e, R, log, t_run) for e in eps}


def _tiebreak(engines, eps, key, repo, spans_of, forced, keep=False):
    """One tiebreak model over spans_of(e) for every episode in one batch; per-span cache.
    keep: the cache of an earlier round with this model is extended, not reset."""
    jobs = []
    for e in eps:
        if 3 not in e.todo or e.spans is None:
            continue
        det = tiebreak_det(getattr(e, "decode", ()))
        kt = key_tiebreak(e.fp, repo, e.prompt, det)
        if not keep or key not in getattr(e, "tb", {}):
            cached = {} if forced("tb_" + key) else (e.cache.get("tb_" + key, kt) or {})
            e.__dict__.setdefault("tb", {})[key] = cached
        missing = [x for x in spans_of(e) if span_key(x) not in e.tb[key]]
        if missing:
            jobs.append({"id": e.stem, "wav": str(e.wav), "duration": e.duration, "prompt": e.prompt,
                         **det,
                         "spans": [{"start": x["start"], "end": x["end"]} for x in missing], "ep": e})
    if not jobs:
        return
    res = engines.tiebreak(key, repo, jobs)
    for j in jobs:
        e, r = j["ep"], res.get(j["id"])
        if not r or not r.get("ok"):
            e.fail("tiebreak", (r or {}).get("error", f"{key} produced no output"))
            continue
        e.tb[key].update(r["data"])
        e.cache.put("tb_" + key, key_tiebreak(e.fp, repo, e.prompt, tiebreak_det(getattr(e, "decode", ()))), e.tb[key])
        e.walls["tiebreak"] = round(e.walls.get("tiebreak", 0.0) + r["secs"], 1)


def _turbo_prompted(engines, eps, decode, forced, log):
    """prompt_all: turbo again with the names prompt in every window; replaces e.turbo
    (the two-witness gate still drops what only it heard over silence: prompt leakage)."""
    for e in eps:
        e.turbo_prompt = P.names_prompt(e.base_prompt, e.lex) if e.lex else e.base_prompt
    kp = lambda e: key_turbo(e.fp, decode, e.turbo_prompt)  # noqa: E731
    need = [e for e in eps if forced("turbo_prompt") or e.cache.get("turbo_prompt", kp(e)) is None]
    if need:
        res = engines.turbo([{"id": e.stem, "wav": str(e.wav), "ep": e,
                              "opts": turbo_opts(decode, e.turbo_prompt, e.duration)} for e in need])
        for e in need:
            r = res.get(e.stem)
            if not r or not r.get("ok"):
                e.prompt_fallback = str((r or {}).get("error"))
                log(f"[watchdog] {e.stem}: prompted turbo failed ({(r or {}).get('error')}); "
                    f"FELL BACK to plain turbo (budget {prompt_budget_s(e.duration)}s)")
                continue
            e.walls["turbo_prompt"] = r["secs"]
            e.cache.put("turbo_prompt", kp(e), r["data"])
    for e in eps:
        got = e.cache.get("turbo_prompt", kp(e))
        if got:
            e.prompt_fallback = None
            e.turbo = got
            log(f"[turbo-prompt] {e.stem}: {len(got['segments'])} segments, prompt={e.turbo_prompt!r}")


def _turbo_wordprobs(engines, eps, decode, forced, log):
    """wordprob: a word_timestamps turbo side-car; only its word probabilities are used."""
    k = lambda e: key_turbo(e.fp, decode & {"wordprob", "cond"})  # noqa: E731
    need = [e for e in eps if forced("turbo_wp") or e.cache.get("turbo_wp", k(e)) is None]
    if need:
        res = engines.turbo([{"id": e.stem, "wav": str(e.wav), "ep": e,
                              "opts": turbo_opts(decode & {"wordprob", "cond"})} for e in need])
        for e in need:
            r = res.get(e.stem)
            if not r or not r.get("ok"):
                log(f"[warn] {e.stem}: word-probability turbo failed ({(r or {}).get('error')}); vote without probs")
                continue
            e.walls["turbo_wp"] = r["secs"]
            e.cache.put("turbo_wp", k(e), r["data"])
    for e in eps:
        e.turbo_wp = (e.cache.get("turbo_wp", k(e)) or {}).get("segments")


def _word_inputs(e, spell):
    """(turbo, ultra, valid, names table, names); the tiebreak texts' words are spell-checked
    too, so a word only the tiebreak heard can count as valid."""
    import wordvote as WV
    turbo, ultra = e.turbo_kept, e.ultra["segments"]
    opts = _build_opts(e, 3)
    names = [n for ns in (opts.get("names") or {}).values() for n in ns]
    names += [n for n in _lexicon_names(e) if " " in n]  # multi-word names ('Anne Marie'): the table keeps one-word names only
    if spell is None:
        import spellcheck
        lang = L.current()
        spell = lambda ws: spellcheck.check(ws, e.cache.path(f"spell_{lang['code']}"), language=lang["spell"])  # noqa: E731
    tb_segs = [{"text": t} for t in getattr(e, "tb", {}).get("lv3p", {}).values() if t]
    valid = WV.validity(turbo, ultra, spell(WV.spell_words(turbo, list(ultra) + tb_segs)), names)
    return turbo, ultra, valid, opts.get("names"), names


def _tb_texts(e, key="lv3p"):
    spans = list(e.spans or []) + list(getattr(e, "tb_extra", []))
    tb = getattr(e, "tb", {}).get(key, {})
    return [(x["start"], x["end"], tb.get(span_key(x), "")) for x in spans if tb.get(span_key(x))]


def _extra_tb_spans(e, spell, key):
    """A2: the vote's undecided disputes (both phrasings valid, differ in meaning) not yet
    covered by a tiebreak span -> [{start, end}]."""
    import wordvote as WV
    turbo, ultra, valid, table, names = _word_inputs(e, spell)
    _, st = WV.vote(turbo, ultra, valid, table, names, _tb_texts(e, key), fallback="t", vad=getattr(e, "vad", None))
    have = [(x["start"], x["end"]) for x in e.spans]
    return [{"start": a, "end": b} for a, b in WV.tiebreak_spans(st["undecided"], have)]


def _word_vote(e, spell, log, vote="word"):
    """vote word*: turbo cue slots (after the two-witness gate) get the word-level
    parakeet+turbo vote; the shared build (rules, sound-alikes, clean, snap) runs on them."""
    import wordvote as WV
    use_tb, turbo_fb, _ = WORD_MODES[vote]
    turbo, ultra, valid, table, names = _word_inputs(e, spell)
    tb = _tb_texts(e) if use_tb else []
    wp = getattr(e, "turbo_wp", None) if "wordprob" in getattr(e, "decode", ()) else None
    if wp:
        turbo = WV.attach_probs(turbo, wp)
    t0 = time.time()
    segs, st = WV.vote(turbo, ultra, valid, table, names, tb,
                       fallback="t" if turbo_fb else "p", vad=getattr(e, "vad", None) if turbo_fb else None,
                       tb_words=WORD_MODES[vote][2],
                       probs=(WV.PROB_HI, WV.PROB_LO) if wp else None)
    e.walls["word_vote"] = round(time.time() - t0, 1)
    st = dict(st, mode=vote if (tb or not use_tb) else "word-notb", tb_spans=len(tb),
              extra_tb_spans=len(getattr(e, "tb_extra", [])))
    st["undecided"] = st["undecided"][:60]
    e.turbo_kept, e.word_vote = segs, st
    log(f"[word-vote] {e.stem}: agree={st['agree']} parakeet={st['p']} turbo={st['t']} "
        f"p_only={st['p_only']} t_only_kept={st['t_only_kept']} dropped={st['t_only_dropped']} why={st['why']}")


def _text(engine_out):
    return " ".join(s["text"] for s in (engine_out or {}).get("segments", []))


def _lexicon_names(e):
    """Show characters + this episode's names (the sound-alike table's source list)."""
    if not (getattr(e, "fl", QUALITY_DEFAULTS)["episode_lexicon"] and getattr(e, "lex", None)):
        return []
    base = list((e.base_lex.get("show") or {}).get("builtin_names") or []) + list(e.base_lex.get("characters", {}))
    return base + [x["name"] for x in e.lex["names"] if x["source"] != "title_common"]


def _build_opts(e, p):
    """Per-pass build options from the quality flags (P1 has no parakeet yet)."""
    fl = getattr(e, "fl", QUALITY_DEFAULTS)
    opts = {"no_merge": fl["no_merge"]}
    if p >= 3 and fl["snap_starts"] and getattr(e, "uwords", None):
        opts["words"] = e.uwords
    if fl["episode_lexicon"] and getattr(e, "lex", None):
        must = e.base_lex.get("must_not_touch", {})
        protected = {P.fold(k.split(" ")[0]) for k in must}
        opts["names"] = P.soundalike_table(_lexicon_names(e), protected)
        opts["common"] = P.lowercase_seen(_text(e.turbo), _text(getattr(e, "ultra", None)))
        opts["protected"] = protected
        opts["titles"] = (e.base_lex.get("show") or {}).get("titles", [])
    return opts


def _quality_extra(e):
    """What the precision changes did, for passes.json."""
    out = {"quality_flags": dict(getattr(e, "fl", QUALITY_DEFAULTS))}
    if getattr(e, "decode", None):
        out["decode"] = sorted(e.decode)
        if getattr(e, "turbo_prompt", None):
            out["turbo_prompt"] = e.turbo_prompt
            out["prompt_fallback"] = getattr(e, "prompt_fallback", None)  # None = prompted text used
    if getattr(e, "lex", None):
        out["lexicon"] = e.lex
        out["names_prompt"] = getattr(e, "prompt", None) or P.names_prompt(getattr(e, "base_prompt", None) or CE.default_prompt(), e.lex)
        if (getattr(e, "base_lex", None) or {}).get("show"):
            out["show"] = {k: e.base_lex["show"][k] for k in ("name", "version")}
    if out["quality_flags"]["two_witness"] and getattr(e, "dropped", None) is not None:
        out["hallucination_drops"] = {"n": len(e.dropped), "cues": e.dropped[:30]}
    if getattr(e, "word_vote", None):
        out["word_vote"] = e.word_vote
    if e.spans is not None:
        out["presence_spans"] = sum(1 for x in e.spans if x.get("presence"))
    return out


def _models_for(p):
    used = {1: ["turbo"], 2: ["turbo", "ultra"], 3: ["turbo", "ultra", "lv3p", "turbop"]}[p]
    repos = {"turbo": CE.TURBO_REPO, "ultra": CE.ULTRA_REPO, "lv3p": CE.LV3_REPO, "turbop": CE.TURBO_REPO}
    pkgs = {"turbo": "mlx-whisper", "lv3p": "mlx-whisper", "turbop": "mlx-whisper", "ultra": "parakeet-mlx"}
    return {k: {"repo": repos[k], "rev": model_rev(repos[k]), "pkg": pkg_version(pkgs[k])} for k in used}


def _record(e, p, R, accepted, reason, words, cues, sha, force, log, extra=None):
    entry = {"pass": p, "engine": PASS_ENGINE[p], "started": e.started.get(p) or now_iso(),
             "finished": now_iso(), "models": _models_for(p),
             "walls": {k: v for k, v in e.walls.items()
                       if k in {1: ("extract", "consensus_turbo"), 2: ("consensus_ultra", "disputes"),
                                3: ("tiebreak",)}[p]},
             "words": words, "cues": cues, "accepted": accepted, "reason": reason, "sha256": sha,
             "lexicon_version": LEXICON_VERSION, "forced": force is not None and p >= force}
    entry.update(extra or {})
    e.manifest.data["audio"] = {"fingerprint": e.fp, "duration": round(e.duration, 3)}
    e.manifest.record(entry)
    e.passes_run.append(entry)
    log(f"[pass] {e.stem}: P{p} accepted={accepted} words={words and words.get('out')} "
        f"cues={cues} reason={reason}")


def _build_and_commit(e, p, R, spans, rules, lex_version, force, log):
    t0 = time.time()
    turbo = getattr(e, "turbo_kept", None) if p >= 3 else None
    final, merged, cstats, words = build_cues(R, turbo if turbo is not None else e.turbo["segments"],
                                              spans, e.duration, rules, _build_opts(e, p))
    log(f"[words] {e.stem}: P{p} in={words['in']} expected_out={words['expected_out']} out={words['out']} "
        f"lost={words['lost']} ({words['lost_pct']}%) junk={words['junk_dropped']}")
    prev_words = None
    for q in range(p - 1, 0, -1):  # nearest accepted ladder pass that changed the SRT
        en = e.manifest.entry(q)
        if en and en.get("accepted") and en.get("words"):
            prev_words = en["words"]["out"]
            break
    ok, reason, metrics = gate(final, words, prev_words)
    header = ["[subgen]",
              f"mode=ladder pass={p} engine={PASS_ENGINE[p]} final={len(final)} "
              f"disputed={len(spans)}"]
    out = e.pass_path(p)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    R.write_ab_srt(final, tmp, header)
    os.replace(tmp, out)  # the pass's own output, always kept
    sha = sha256_file(out)
    # manual edit: never clobber a file the ladder did not write
    cur = e.manifest.data.get("current_sha256")
    if ok and e.main.is_file() and cur and sha256_file(e.main) != cur:
        ok, reason = False, "manual_edit_detected: main SRT differs from the last accepted output; left untouched"
    if ok:
        if e.main.is_file():  # keep what is being replaced under the pass that wrote it (0 = pre-ladder)
            keep = e.pass_path(e.manifest.data.get("current_pass") or 0)
            if not keep.exists():
                keep.write_bytes(e.main.read_bytes())
        tmp2 = e.main.with_name(e.main.name + f".tmp{os.getpid()}")
        tmp2.write_bytes(out.read_bytes())
        os.replace(tmp2, e.main)
        e.manifest.data["current_sha256"] = sha256_file(e.main)
        e.manifest.data["current_pass"] = p
        if p == 3:
            _write_candidates(e, final, merged, spans, lex_version, R)
    e.walls[f"build_p{p}"] = round(time.time() - t0, 1)
    q = {"snap": cstats.get("snap"), "soundalike_fixes": cstats.get("soundalike_fixes"),
         "quality_flags": dict(getattr(e, "fl", QUALITY_DEFAULTS))}
    if p == 3:
        q.update(_quality_extra(e), picks=_picks(spans), disputed_spans=len(spans),
                 presence_dropped=sum(1 for x in spans if x.get("pick") == "none"))
    _record(e, p, R, ok, reason, words, len(final), sha, force, log, extra=q)
    e.last_final = final if ok else getattr(e, "last_final", None)
    e.words = words
    e.cstats = cstats


def _picks(spans):
    out = {}
    for x in spans:
        out[x["pick"]] = out.get(x["pick"], 0) + 1
    return out


def _write_candidates(e, final, merged, spans, lex_version, R):
    cues_out = []
    for c in final:
        source, span = CE.source_of(c, spans)
        cues_out.append({"start": round(c["start"], 3), "end": round(c["end"], 3),
                         "text": " ".join(c["text"].split()), "source": source,
                         **({"span": span} if span is not None else {})})
    keep = ("start", "end", "n", "why", "sim", *CE.CANDIDATES, "pick", "scores")
    obj = {"stem": e.stem, "pass": 3, "duration": round(e.duration, 3), "lexicon_version": lex_version,
           "cues": cues_out, "disputed_spans": [{k: x.get(k) for k in keep} for x in spans]}
    atomic_write(e.outdir / f"{e.stem}.ab-engine.candidates.json", json.dumps(obj, ensure_ascii=False, indent=1))


def _finalize(e, R, log, t_run):
    """Per-episode result for the runner (timings.json, manifest.csv, [done]/[FAIL])."""
    has_output = e.main.is_file()
    if e.err:
        return {"status": "failed", "fail_stage": e.err[0], "error": e.err[1], "walls": e.walls,
                "keep_output": has_output, "wall_total": round(sum(e.walls.values()), 1),
                "info": {"stem": e.stem, "src": str(e.src)}}
    if not e.passes_run and e.todo == []:
        return {"status": "noop", "level": e.manifest.level()}
    if not e.passes_run:
        return {"status": "failed", "fail_stage": "no_pass", "error": "no pass ran", "walls": e.walls,
                "keep_output": has_output, "wall_total": 0.0, "info": {"stem": e.stem, "src": str(e.src)}}
    level = e.manifest.level()
    if not has_output:
        rej = [f"P{x['pass']}: {x['reason']}" for x in e.passes_run if not x.get("accepted")]
        return {"status": "failed", "fail_stage": "gate_rejected", "error": "; ".join(rej)[-300:] or "no output",
                "walls": e.walls, "keep_output": False, "wall_total": round(sum(e.walls.values()), 1),
                "info": {"stem": e.stem, "src": str(e.src)}}
    cues = R.parse_srt(e.main)
    final = [{"start": c["start"], "end": c["end"], "text": c["text"]} for c in cues]
    src_n = sum(1 for c in final if R.is_src_cue(c["text"]))
    p3 = e.manifest.entry(3)
    mode = "consensus" if level >= 3 else "fast"
    rejected = [f"P{x['pass']}: {x['reason']}" for x in e.passes_run if not x.get("accepted")]
    total = round(sum(e.walls.values()), 1)
    words = (p3 or e.manifest.entry(1) or {}).get("words")
    meta = {"engine": "ab-engine", "mode": mode, "status": "ok",
            "B_capped": False, "input": str(e.src), "model_a": CE.TURBO_REPO,
            "model_b": CE.ULTRA_REPO if level >= 2 else None,
            "post_llm": None, "walls": {k: v for k, v in e.walls.items() if not k.startswith("build_")},
            "wall_total": total, "duration_s": round(e.duration, 1), "pass_level": level,
            "passes_run": [x["pass"] for x in e.passes_run], "passes_rejected": rejected,
            "cues": {"A": len(e.turbo["segments"]) if e.turbo else None,
                     "B": len(e.ultra["segments"]) if e.ultra else None,
                     "final": len(final), "final_src": src_n},
            "consensus": {"disputed_spans": len(e.spans) if e.spans is not None else None,
                          "disputed_s": round(sum(x["end"] - x["start"] for x in e.spans or []), 1),
                          "picks": (p3 or {}).get("picks"), "words": words,
                          "lexicon_version": LEXICON_VERSION},
            "first_real": R.first_real_start(final), "needs_ab": False, "heartbeat": False,
            "gate": {"fire": bool(e.spans), "why": f"ladder P{level}" + (f" ({'; '.join(rejected)})" if rejected else "")},
            "retry": {"ran": False, "note": "ladder: tiebreak instead"},
            "canary": {"ran": False, "note": "ladder: no canary"}, "clean": getattr(e, "cstats", {}),
            "out": [e.main.name, f"{e.stem}.ab-engine.timings.json", f"{e.stem}.ab-engine.passes.json"]}
    return meta
