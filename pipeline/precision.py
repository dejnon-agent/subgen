#!/usr/bin/env python3
"""Precision helpers for the consensus ladder (pure: evidence in, cues out).

  A  two witnesses   a turbo cue nobody else heard (parakeet has no similar
                     words there) AND the VAD hears no speech is a
                     hallucination: dropped. Heard by the VAD only: kept, the
                     span is marked `presence` and P3 keeps it only when the
                     two tiebreakers agree with each other.
  B  no merging      a disputed span's pick is cut back onto the turbo cue
                     slots it replaced (word alignment), so two speakers that
                     turbo kept apart stay apart.
  C  start snapping  a cue start moves to the first word onset parakeet heard
                     (minus a 0.1 s lead) when that word aligns with the cue's
                     first word.
  D  episode lexicon names from the title, the episode's character list and
                     capitalised tokens both engines produce; a French-ish
                     phonetic key maps near-miss spellings onto them.

Evidence: turbo segments, parakeet sentences (with "words": [[s, e, w]] since
ultra cache v2; older caches fall back to words spread evenly), and silero
speech regions [[s, e]]. Whisper avg_logprob / no_speech_prob were flat on
this show, so cross-engine agreement is the signal.
"""
import difflib
import hashlib
import re
import unicodedata

import languages as L

WITNESS_MIN = 0.34   # share of a cue's words the other engine must also have heard
WITNESS_PAD = 0.5    # seconds around a cue searched for the other engine's words
SPEECH_MIN = 0.2     # share of a cue covered by VAD speech that counts as speech
TB_AGREE = 0.5       # two tiebreakers at least this similar = a second witness
SNAP_LEAD = 0.1      # seconds shown before the first word onset
SNAP_BLOCK = 2       # a cue's first word counts as aligned inside a run of >= 2 matching words
SNAP_MAX = 15.0      # never shift a start further than this (turbo drifts up to ~10 s after music)
SNAP_FAR = 3.0       # a shift later than this needs a run of >= SNAP_FAR_BLOCK matching words
SNAP_FAR_BLOCK = 4
SNAP_MAX_DUR = 7.0   # a cue that moved later never grows past this (or its old length)
MIN_DUR = 1.0
MIN_GAP = 0.04
NAME_KEY_DIST = ((6, 1), (7, 2))  # (min key length, max phonetic-key edit distance) for a sound-alike
TITLE_KEY_MIN = 4    # after a title word ("Général Botus") a 1-edit sound-alike counts from 4 key letters
JOIN_KEY_MIN = 9     # a name heard as two words is only matched for names with 9+ key letters
JOIN_DIST_SHARE = 0.4  # ... within this share of the name key length


# ---------------------------------------------------------------- words

def fold(text):
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def norm_words(text):
    return re.findall(r"[a-z0-9]+", fold(text).replace("'", " ").replace("’", " "))


def all_words(ultra_segments):
    """Flat [[start, end, word]] for the whole episode."""
    out = []
    for s in ultra_segments:
        ws = s.get("words")
        if ws is None:  # pre-v2 cache: spread the sentence evenly
            toks = s["text"].split()
            step = (s["end"] - s["start"]) / max(1, len(toks))
            ws = [[s["start"] + i * step, s["start"] + (i + 1) * step, w] for i, w in enumerate(toks)]
        out.extend(ws)
    return sorted(out, key=lambda w: w[0])


def words_between(words, s, e):
    return [w for w in words if s <= (w[0] + w[1]) / 2 <= e]


def support(text, other_text):
    """Share of `text`'s words that `other_text` also has, in order."""
    a, b = norm_words(text), norm_words(other_text)
    if not a:
        return 1.0
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(blk.size for blk in m.get_matching_blocks()) / len(a)


def witness_support(cue, words, pad=WITNESS_PAD):
    near = words_between(words, cue["start"] - pad, cue["end"] + pad)
    return support(cue["text"], " ".join(w[2] for w in near))


def speech_share(vad, s, e):
    if e <= s:
        return 0.0
    got = sum(max(0.0, min(e, b) - max(s, a)) for a, b in vad)
    return got / (e - s)


# ---------------------------------------------------------------- A: two witnesses

def presence_gate(turbo, words, vad):
    """(kept, dropped): a turbo cue with no second witness AND no VAD speech is
    dropped. Without a speech map nothing is dropped."""
    if vad is None:
        return list(turbo), []
    kept, dropped = [], []
    for t in turbo:
        sup = witness_support(t, words)
        speech = speech_share(vad, t["start"], t["end"])
        if sup < WITNESS_MIN and speech < SPEECH_MIN and norm_words(t["text"]):
            dropped.append({"start": round(t["start"], 2), "end": round(t["end"], 2),
                            "text": t["text"].strip(), "support": round(sup, 2), "speech": round(speech, 2)})
        else:
            kept.append(t)
    return kept, dropped


def mark_presence(spans, words, pad=WITNESS_PAD):
    """Presence-disputed = parakeet heard NO word there at all (different words
    is an ordinary content dispute, settled by the vote)."""
    for x in spans:
        x["presence"] = not words_between(words, x["start"] - pad, x["end"] + pad)
    return spans


INDEPENDENT_PAIRS_EXCLUDED = {frozenset(("turbo", "turbop"))}  # same model: not a second witness


def tiebreak_agrees(candidates, sim):
    """Two candidates agree (>= TB_AGREE) and are not the same model twice.
    candidates: {source: sanitised text}."""
    c = {k: v for k, v in candidates.items() if v}
    keys = sorted(c)
    return any(sim(c[a], c[b]) >= TB_AGREE for i, a in enumerate(keys) for b in keys[i + 1:]
               if frozenset((a, b)) not in INDEPENDENT_PAIRS_EXCLUDED)


# ---------------------------------------------------------------- B: no merging

def split_by_slots(text, slots):
    """Cut `text` onto the turbo cue slots [(start, end, turbo_text)] it
    replaces: each picked word goes to the slot of the turbo word it aligns
    with; unaligned words follow their left neighbour. Empty slots vanish."""
    toks = text.split()
    if len(slots) <= 1 or not toks:
        return [{"start": slots[0][0], "end": slots[0][1], "text": text}] if toks else []
    ref, owner = [], []
    for k, (_, _, t) in enumerate(slots):
        for w in norm_words(t):
            ref.append(w)
            owner.append(k)
    keys = [" ".join(norm_words(t)) or "\0" for t in toks]
    flat, flat_tok = [], []  # one entry per normalised word, pointing at its token
    for i, k in enumerate(keys):
        for w in k.split():
            flat.append(w)
            flat_tok.append(i)
    slot_of = [None] * len(toks)
    m = difflib.SequenceMatcher(None, flat, ref, autojunk=False)
    for blk in m.get_matching_blocks():
        for d in range(blk.size):
            i = flat_tok[blk.a + d]
            if slot_of[i] is None:
                slot_of[i] = owner[blk.b + d]
    first = next((s for s in slot_of if s is not None), 0)
    cur = first
    for i, s in enumerate(slot_of):  # monotone: never jump back to an earlier slot
        cur = cur if s is None else max(cur, s)
        slot_of[i] = cur
    out = []
    for k, (s, e, _) in enumerate(slots):
        piece = " ".join(t for t, o in zip(toks, slot_of) if o == k)
        if piece:
            out.append({"start": s, "end": e, "text": piece})
    return out


# ---------------------------------------------------------------- C: start snapping

def align_onsets(cues, words, min_block=SNAP_BLOCK):
    """One global word alignment of all cue text against parakeet's words.
    Returns {cue index: (onset of its first word, end of its last aligned word,
    length of the matching run holding that first word)}.
    Only runs of >= min_block consecutive matching words count, and only when
    the cue's first word (or its second, after a short first word: onset then
    includes ~0.3 s for it) is part of one. Robust to turbo's 10 s offsets."""
    seq, owner, pos = [], [], []
    for k, c in enumerate(cues):
        for i, w in enumerate(norm_words(c["text"])):
            seq.append(w)
            owner.append(k)
            pos.append(i)
    ref, ref_t = [], []
    for w in words:
        for x in norm_words(w[2]):
            ref.append(x)
            ref_t.append((w[0], w[1]))
    first, last = {}, {}
    for blk in difflib.SequenceMatcher(None, seq, ref, autojunk=False).get_matching_blocks():
        if blk.size < min_block:
            continue
        for d in range(blk.size):
            k, i, (ts, te) = owner[blk.a + d], pos[blk.a + d], ref_t[blk.b + d]
            if k not in first or i < first[k][0]:
                first[k] = (i, ts, blk.size)
            last[k] = max(last.get(k, 0.0), te)
    out = {}
    for k, (i, ts, size) in first.items():
        lead_word = norm_words(cues[k]["text"])[0]
        if i == 0:
            out[k] = (ts, last[k], size)
        elif i == 1 and len(lead_word) <= 3:
            out[k] = (ts - 0.3, last[k], size)
    return out


def snap_starts(cues, words, lead=SNAP_LEAD):
    """(cues, stats). Each aligned cue starts at onset - lead: never later than
    the onset, never more than SNAP_MAX s away, never out of order. A cue that
    moved later stretches its end over its last aligned word. Ends are then
    clipped so no cue overlaps the next, keeping MIN_DUR where there is room."""
    out = [dict(c) for c in cues]
    al = align_onsets(out, words)
    st = {"snapped": 0, "earlier": 0, "unaligned": len(out) - len(al), "moved_s": 0.0}
    starts = [c["start"] for c in out]
    for k in sorted(al):
        new = al[k][0] - lead
        far = new - starts[k] > SNAP_FAR and al[k][2] < SNAP_FAR_BLOCK  # repeated phrases mislead short runs
        if 0.05 < abs(new - starts[k]) <= SNAP_MAX and not far:
            starts[k] = max(0.0, new)
    for k in range(1, len(out)):  # out of order (a bad alignment): keep the old start
        if starts[k] < starts[k - 1] + MIN_GAP:
            starts[k] = out[k]["start"] if out[k]["start"] >= starts[k - 1] + MIN_GAP else starts[k - 1] + MIN_GAP
    for k, c in enumerate(out):
        new, end = starts[k], c["end"]
        if new > c["start"]:
            end = max(end, al[k][1] + 0.2, new + MIN_DUR) if k in al else max(end, new + MIN_DUR)
            end = min(end, new + max(SNAP_MAX_DUR, c["end"] - c["start"]))
        if k + 1 < len(out):
            end = min(end, starts[k + 1] - MIN_GAP)
        if end - new < MIN_DUR and new != c["start"]:
            end = min(new + MIN_DUR, starts[k + 1] - MIN_GAP) if k + 1 < len(out) else new + MIN_DUR
        if new != c["start"]:
            st["moved_s"] += new - c["start"]
            st["earlier" if new < c["start"] else "snapped"] += 1
        c["start"], c["end"] = new, max(end, new + 0.3)
    st["moved_s"] = round(st["moved_s"], 1)
    return out, st


# ---------------------------------------------------------------- D: lexicon + sound-alikes

def stop_words():
    return L.current()["stop"]


def title_words(stem):
    """'12.Le Grand Marcel' -> ['Grand', 'Marcel']."""
    title = re.sub(r"^\d+\.\s*", "", stem)
    return [w for w in re.findall(r"[^\W\d_][\w-]*", title) if len(w) > 2 and fold(w) not in stop_words()]


def _sentence_initial(text):
    """Positions (char offsets) of tokens that start a sentence."""
    return {m.end() for m in re.finditer(r"(?:^|[.!?…]\s*|^\s*-\s*|\n)", text)}


def capitalised_mid(text):
    """Capitalised tokens not at a sentence start."""
    starts = _sentence_initial(text)
    return [m.group() for m in re.finditer(r"\b[A-ZÀ-Ý][\w'-]+", text) if m.start() not in starts]


def lowercase_seen(*texts):
    return {fold(w) for t in texts for w in re.findall(r"\b[a-zà-ÿ][\w-]*", t)}


def discovered_names(turbo_text, ultra_text, known):
    """Capitalised mid-sentence tokens BOTH engines produce that are not common
    words (never written lowercase by either engine, not in the stoplist) and
    not a sound-alike of a known name: both engines can share
    misspellings of a name, which the sound-alike fixer
    maps back; they must never reach the prompt."""
    known_keys = {fr_key(k) for k in known}
    low = lowercase_seen(turbo_text, ultra_text)
    def cands(t):
        return {w.strip("'-") for w in capitalised_mid(t) if len(w) > 2}
    both = cands(turbo_text) & cands(ultra_text)
    return sorted(w for w in both if fold(w) not in stop_words() and fold(w) not in low
                  and fold(w) not in known
                  and not any(_dist(fr_key(w), k) <= 2 for k in known_keys))


def episode_lexicon(stem, turbo_text, ultra_text, lex):
    """{names: [{name, source}], prompt_names: [...]}: the user's terms + title words + discovered names."""
    base = list(lex.get("characters", {}))
    known = {fold(n) for n in base}
    names = []
    def add(name, source):
        if name and fold(name) not in {fold(x["name"]) for x in names}:
            names.append({"name": name, "source": source})
    low = lowercase_seen(turbo_text, ultra_text)
    use_title = (lex.get("show") or {}).get("title_words", True)  # a show can opt out (one-off film titles)
    for w in (title_words(stem) if use_title else []):
        add(w, "title" if fold(w) not in low else "title_common")
    pieces = name_pieces(turbo_text + "\n" + ultra_text, base + [x["name"] for x in names])
    for w in discovered_names(turbo_text, ultra_text, known):
        if fold(w) in pieces:
            continue  # the second half of a long name heard as two words is not a new name
        add(w, "engines")
    prompt = [x["name"] for x in names if x["source"] in ("episode", "title", "engines")]
    return {"names": names, "prompt_names": prompt}


def name_pieces(text, names):
    """Folded tokens of two-word spans in `text` that sound like ONE long known name."""
    table = soundalike_table(names)
    out = set()
    for m in _JOINED.finditer(text):
        if joined_soundalike(m.group(), table):
            out |= {fold(t) for t in re.findall(r"[^\W\d_]+", m.group())}
    return out


def names_prompt(base_prompt, ep_lex, max_extra=3, max_chars=160):
    """The base names prompt + a few episode names. SHORT: long prompts made
    the tiebreakers collapse."""
    have = fold(base_prompt)
    extra = [n for n in ep_lex.get("prompt_names", []) if fold(n) not in have][:max_extra]
    out = base_prompt.rstrip(".")
    for n in extra:
        if len(out) + len(n) + 3 > max_chars:
            break
        out += ", " + n
    return out + "."


def phonetic_key(word):
    """Crude phonetic key of the active language's spelling: 'Marcelline' == 'Marselin' (fr). Sound-alike
    fixing compares these keys. Rules live in languages.py."""
    prof = L.current()
    w = re.sub(r"[^a-z]", "", fold(word))
    for a, b in prof["key_rules"]:
        w = re.sub(a, b, w)
    w = re.sub(r"(.)\1+", r"\1", w)
    for silent in prof["silent"]:  # plural s, mute e, then one mute consonant
        w = re.sub(r"(?<=..)" + silent, "", w)
    return w


fr_key = phonetic_key  # old name


def _dist(a, b):
    """Levenshtein distance (small strings)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def soundalike_table(names, protected=()):
    """{fr_key: name} for single-token names of 5+ letters."""
    table = {}
    for n in names:
        if " " in n or len(n) < 5 or fold(n) in protected:
            continue
        table.setdefault(fr_key(n), set()).add(n)
    return table


def soundalike(word, table, common=(), loose=False):
    """The one lexicon name `word` sounds like, or None (ambiguous / not close /
    a common word / already a name). loose (the word follows a title such as
    'Général'): a key edit distance of 1 counts from 4 key letters on."""
    f = fold(word)
    if len(word) < 4 or f in stop_words() or f in common:
        return None
    if any(f.startswith(fold(n)) for ns in table.values() for n in ns):
        return None  # already a name, or a coinage built on one ('Marcelinette')
    k = fr_key(word)
    hits = set(table.get(k, ()))
    if not hits:
        allowed = max((d for n, d in NAME_KEY_DIST if len(k) >= n), default=0)
        min_len = NAME_KEY_DIST[0][0]
        if loose and len(k) >= TITLE_KEY_MIN:
            allowed, min_len = max(allowed, 1), TITLE_KEY_MIN
        for key, ns in table.items():
            if allowed and min(len(key), len(k)) >= min_len and _dist(k, key) <= allowed:
                hits |= ns
    return next(iter(hits)) if len(hits) == 1 else None


def joined_soundalike(span, table, common=()):
    """A long name heard as two words ('Bella Donna' -> 'Belladonna'): the joined phonetic key within JOIN_DIST_SHARE of a
    single-token name of JOIN_KEY_MIN+ key letters. None unless exactly one."""
    toks = re.findall(r"[^\W\d_]+", span)
    if any(fold(t) in stop_words() - {"qu"} or fold(t) in common for t in toks[-2:]):
        return None
    if any(fold(t).startswith(fold(n)) for t in toks[-2:] for ns in table.values() for n in ns):
        return None
    k = fr_key("".join(toks))
    hits = {n for key, ns in table.items() if len(key) >= JOIN_KEY_MIN
            and _dist(k, key) <= JOIN_DIST_SHARE * len(key) for n in ns}
    return next(iter(hits)) if len(hits) == 1 else None


_CAP = r"[A-ZÀ-Ý][a-zà-ÿ]"
_JOINED = re.compile(r"(?:\b[Qq]u['’])?\b" + _CAP + r"{2,}[ -]" + _CAP + r"{3,}\b")
_TITLED = re.compile(r"(\w+)(\s+)$")


def fix_soundalikes(text, table, common=(), protected=(), titles=()):
    """Rewrite capitalised near-miss names. (text, [(from, to)]).
    titles (per-show, e.g. 'général'): a word right after one matches loosely."""
    fixes = []
    titles = {fold(t) for t in titles}

    def rep_joined(m):
        hit = joined_soundalike(m.group(), table, common)
        if hit:
            fixes.append((m.group(), hit))
            return hit
        return m.group()

    def rep(m):
        w = m.group()
        if fold(w) in protected:
            return w
        exact = {n for ns in table.values() for n in ns if fold(n) == fold(w) and n != w and n[:1] == w[:1]}
        if len(exact) == 1:  # 'Andre' -> 'André': the lexicon spelling (accents)
            fixes.append((w, next(iter(exact))))
            return next(iter(exact))
        prev = _TITLED.search(m.string[:m.start()])
        loose = bool(prev) and fold(prev.group(1)) in titles
        hit = soundalike(w, table, common, loose=loose)
        if hit and fold(hit).rstrip("s") == fold(w).rstrip("s") and fold(hit) != fold(w):
            hit = None  # 'Romain' vs 'Romains': only grammatical number differs, never change it
        if hit and re.search(r"(?:[^aeiouy]|e)s$", fold(w)) and not hit.endswith("s"):  # plural s of a name
            hit += "s"
        if hit:
            fixes.append((w, hit))
            return hit
        return w
    if any(len(k) >= JOIN_KEY_MIN for k in table):
        text = _JOINED.sub(rep_joined, text)
    return re.sub(r"\b[A-ZÀ-Ý][a-zà-ÿ]{3,}\b", rep, text), fixes


# ---------------------------------------------------------------- per-show lexicons

def show_for(lex, path):
    """(name, entry) of the first show in lex["shows"] whose `match` regex hits
    the source path (folder or file name); (None, {}) for the global list."""
    for name, show in (lex.get("shows") or {}).items():
        if show.get("match") and re.search(show["match"], str(path)):
            return name, show
    return None, {}


def show_names(show):
    """The show's proper names (characters, places, capitalised peoples)."""
    return [n for key in ("characters", "places", "peoples") for n in show.get(key, [])
            if n[:1].isupper()]


def show_lexicon(lex, path):
    """The lexicon an episode at `path` uses: the global lexicon plus
    the matching show's names, same shape, with lex["show"] = {name, version,
    names_prompt, titles, rules, title_words}. No show: `lex` unchanged."""
    name, show = show_for(lex, path)
    if not name:
        return lex
    base = lex if show.get("inherit_global", True) else {"_meta": lex.get("_meta", {})}
    chars = dict(base.get("characters", {}))
    for n in show_names(show):
        chars.setdefault(n, {"show": name})
    out = {k: v for k, v in base.items() if k != "shows"}
    out["characters"] = chars
    out["show"] = {"name": name, "version": show.get("version"), "names_prompt": show.get("names_prompt"),
                   "titles": list(show.get("titles", [])), "rules": list(show.get("auto_fix_rules", [])),
                   "title_words": show.get("title_words", True), "builtin_names": show.get("builtin_names")}
    return out


def show_rules(show_lex):
    """Compiled show auto_fix_rules [(regex, replace)] (run after the global rules)."""
    return [(re.compile(r["pattern"]), r["replace"]) for r in (show_lex.get("show") or {}).get("rules", [])]


def lexicon_tag(base_version, show_lex):
    """Lexicon version for cache keys: global version + show@version."""
    sh = show_lex.get("show")
    return f"{base_version}+{sh['name']}@{sh.get('version')}" if sh else base_version


# ---------------------------------------------------------------- priming (web UI)
def prime_terms(text):
    """Terms from free text: one per line, or comma/semicolon separated. Order kept
    (the first ones are the most important: they fill the short Whisper prompt)."""
    seen, out = set(), []
    for raw in re.split(r"[\n,;]+", text or ""):
        term = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", raw).strip().strip(".")
        if term and fold(term) not in seen:
            seen.add(fold(term))
            out.append(term)
    return out


def prime_prompt(terms, max_chars=160):
    """The short Whisper prompt: leading terms that fit max_chars (long prompts collapse the tiebreakers)."""
    out = ""
    for t in terms:
        nxt = f"{out}, {t}" if out else t
        if len(nxt) + 1 > max_chars:
            break
        out = nxt
    return out + "." if out else None


GENERIC_PROMPT = L.PROFILES["fr"]["prompt"]  # neutral, and never empty: an empty prompt falls back to a default one


def generic_prompt():
    return L.current()["prompt"]


def generic_lexicon(text, stems):
    """A lexicon for ONE-OFF inputs (the web UI): no built-in names, no built-in show. The user's
    terms are the only known names (the first ones also fill the short Whisper prompt); it matches
    only the given source stems."""
    terms = prime_terms(text)
    show = {"version": "prime-" + hashlib.sha1("\n".join(terms).encode()).hexdigest()[:8],
            "match": "|".join(re.escape(s) for s in stems), "inherit_global": False,
            "title_words": False, "names_prompt": prime_prompt(terms) or generic_prompt(),
            "characters": terms, "titles": [], "auto_fix_rules": [], "builtin_names": []}
    return {"_meta": {"version": "generic"}, "shows": {"_prime": show}}
