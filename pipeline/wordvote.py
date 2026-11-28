#!/usr/bin/env python3
"""Word-level vote between parakeet and turbo (ROVER-style), pure: words in, segments out.

  1  words      parakeet words carry real onsets; turbo segments are spread into words
                (character-proportional) - only their ORDER is used for alignment
  2  align      difflib over folded word keys -> equal / replace / insert / delete runs;
                a lone "equal" word more than FAR_S apart in time is treated as a replace.
                Repeats first (unify_repeats): 'Creuse, Creuse, Creuse !' on one side and
                'Creise, creuse, crève !' (same count, sound-alikes) on the other are one chant
  3  choose     agree -> keep. Disagree -> pick_side():
                  a0. a tiebreak re-decode whose words cover more lexicon-name words than
                      either side ('Anne Marie' vs 'Anne Mari' / 'caca'): its words win
                  a. more lexicon-name words (multi-word names count, read with the run's
                     neighbours) or sound-alikes of one on one side wins
                  a2. (A2/A3) a tiebreak re-decode that backs neither side but heard valid words
                      between the run's turbo neighbours: its words are used (audio-backed)
                  b. more valid French words wins (validity = spellchecker / both-engine vocabulary)
                  b2. (--decode wordprob) a turbo run whisper is sure of (lowest word probability
                      >= PROB_HI) beats the tiebreak; one below PROB_LO loses the turbo fallback
                      and is not kept turbo-only (names, validity, a parakeet-only coined word still win)
                  c. the tiebreak re-decode (large-v3 + names prompt, disputed spans only), if any,
                     backs the side it is closer to
                  d. a chooser (A3: a local LLM picks one of the two phrasings in context; it
                     can only pick, never write), if any
                  e. otherwise the fallback side: parakeet (default, better WER and timing) or
                     turbo (A1 "turbo fallback": parakeet's misses are wrong-but-real words
                     that wreck the meaning, turbo's are mostly missing or extra words)
                one side empty: parakeet-only words are kept (parakeet rarely invents);
                turbo-only words are kept only when they are all valid and short or the
                tiebreak heard them (turbo fallback: when the VAD hears speech there)
  4  slots      every voted word goes to a turbo cue slot (quality flag B keeps speakers apart);
                a parakeet-only run far from any turbo word becomes its own slot
  5  timing     a slot runs from its first to its last parakeet word (turbo times only when
                parakeet heard nothing there)

The result has the shape of turbo segments, so the ladder's build_cues (name rules,
sound-alikes, split, clean, start snap) runs on it unchanged.
"""
import difflib
import re

import precision as P

FAR_S = 6.0           # an aligned single word further apart than this is not an agreement
OWN_SLOT_GAP_S = 1.0  # parakeet-only run this far from its neighbour slot -> a slot of its own
TURBO_ONLY_MAX = 4    # turbo-only run kept without tiebreak support when all valid and this short
TB_MIN_SIM = 0.5      # tiebreak backs a side when this much closer to it ...
TB_MARGIN = 0.15      # ... by at least this margin
SPEECH_MIN = 0.2      # turbo fallback: share of a turbo-only run's time the VAD must call speech
FORM_SIM = 0.75       # two valid phrasings this similar in sound differ in form (Romain/Romains), not meaning
TB_PAD_S = 0.3        # extra tiebreak span (A2) padding around a disputed slot
PHRASE_MAX = 3        # disputed runs up to this many words (per side) are judged as one phrase
CTX_WORDS = 40        # chooser context: at most this many words each side
SUB_GAP = 0.7         # DP gap cost inside a longer disputed run (substitution = 1 - similarity)
# coined words no spellchecker knows: a piece starting with one of these stems counts as valid French.
# Empty in generic mode (add stems here for a show-specific vocabulary).
COINED_STEMS = ()
PROB_HI = 0.99        # --decode wordprob: a turbo run this sure (lowest word) beats a tiebreak backing parakeet
PROB_LO = 0.4         # ... and below this it loses the turbo fallback / is not kept turbo-only
REPEAT_SIM = 0.5      # a word this close in sound to a repeated word may be one more repeat of it
REPEAT_SLACK_S = 1.5  # ... when it starts within the repeat run's time, padded by this much


# ---------------------------------------------------------------- words

def key(w):
    return re.sub(r"[^a-z0-9]", "", P.fold(w))


def glue_punct(items, word_of=lambda x: x, set_word=lambda x, w: w):
    """Punctuation-only tokens ('!', '?', '…') ride on the word before them ('amis !')."""
    out = []
    for x in items:
        w = word_of(x)
        if not key(w) and out:
            out[-1] = set_word(out[-1], word_of(out[-1]) + " " + w)
        elif key(w):
            out.append(x)
    return out


def parakeet_words(ultra_segments):
    """[(start, end, display word, sentence index)] in time order."""
    out = []
    for i, s in enumerate(ultra_segments):
        ws = [(float(st), float(en), w, i) for st, en, w in P.all_words([s])]
        out += glue_punct(ws, lambda x: x[2], lambda x, w: (x[0], x[1], w, x[3]))
    return out


def turbo_words(turbo_segments):
    """[(start, end, display word, slot index, probability | None)]: words spread over the
    segment by characters; probability = whisper's word probability when the segment carries
    `words` ([[start, end, word, prob]], word_timestamps=True) and the word is found there."""
    out = []
    for i, s in enumerate(turbo_segments):
        toks = glue_punct(s["text"].split())
        probs = word_probs(toks, s.get("words"))
        total = sum(len(t) + 1 for t in toks) or 1
        t0, dur, acc = float(s["start"]), max(0.01, float(s["end"]) - float(s["start"])), 0
        for t, pr in zip(toks, probs):
            a = t0 + dur * acc / total
            acc += len(t) + 1
            out.append((a, t0 + dur * acc / total, t, i, pr))
    return out


def word_probs(toks, words):
    """Whisper probability of each display token, matched by key in order (punctuation-only
    whisper words ignored); None where the token is not found (cleanup rewrote it)."""
    if not words:
        return [None] * len(toks)
    ws = [(key(w[2]), float(w[3])) for w in words if key(w[2])]
    a, b = [key(t) for t in toks], [k for k, _ in ws]
    out = [None] * len(toks)
    for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(m.size):
            out[m.a + k] = round(ws[m.b + k][1], 3)
    return out


def attach_probs(segments, wt_segments, pad=1.0):
    """Copies of `segments` (plain turbo) carrying the word probabilities of a word_timestamps
    decode of the same audio: its words whose midpoint falls inside the segment (+-pad);
    word_probs() keeps only words found in the segment's text. word_timestamps moves
    whisper's windows, so its text is worse: only its probabilities are used."""
    words = sorted((w for s in wt_segments for w in s.get("words") or []), key=lambda w: w[0])
    out = []
    for s in segments:
        a, b = float(s["start"]) - pad, float(s["end"]) + pad
        out.append(dict(s, words=[w for w in words if a <= (w[0] + w[1]) / 2 <= b]))
    return out


def run_prob(T_sub):
    """Lowest whisper probability of a turbo run; None when any word has none."""
    ps = [w[4] if len(w) > 4 else None for w in T_sub]
    return None if not ps or None in ps else min(ps)


# ---------------------------------------------------------------- alignment

def _repeat_runs(ks):
    """[(i, j)]: ks[i:j] the same non-empty key, 2+ times in a row."""
    out, i = [], 0
    while i < len(ks):
        j = i
        while j < len(ks) and ks[j] == ks[i]:
            j += 1
        if ks[i] and j - i >= 2:
            out.append((i, j))
        i = j
    return out


def _as_word(dst, src):
    """dst's display re-spelt as src's word, keeping dst's case and punctuation:
    ('crève !', 'Creuse,') -> 'creuse !'."""
    core = re.sub(r"^\W+|\W+$", "", src.split()[0])
    m = re.match(r"^(\W*)(.*?)(\W*(?:\s+\W+)*)$", dst)
    head, body, tail = m.group(1), m.group(2), m.group(3)
    core = core[:1].upper() + core[1:] if body[:1].isupper() else core[:1].lower() + core[1:]
    return head + core + tail


def _unify_into(src, dst):
    """dst words re-spelt where src repeats a word and dst has exactly one stretch of the
    same length (in the same time) of sound-alikes of it, one of them the word itself."""
    sk, dk = [key(w[2]) for w in src], [key(w[2]) for w in dst]
    out = list(dst)
    for i, j in _repeat_runs(sk):
        n, k, word = j - i, sk[i], src[i][2]
        t0, t1 = src[i][0] - REPEAT_SLACK_S, src[j - 1][1] + REPEAT_SLACK_S
        like = [t0 <= w[0] <= t1 and word_sim(w[2], word) >= REPEAT_SIM for w in dst]
        wins = [m for m in range(len(dst) - n + 1)
                if all(like[m:m + n]) and k in dk[m:m + n] and any(x != k for x in dk[m:m + n])
                and not (m > 0 and like[m - 1]) and not (m + n < len(dst) and like[m + n])]
        if len(wins) == 1:
            m = wins[0]
            for q in range(m, m + n):
                out[q] = out[q][:2] + (_as_word(out[q][2], word),) + out[q][3:]
    return out


def unify_repeats(pw, tw):
    """(pw, tw) with a chant both engines heard the same number of times spelt alike, so the
    alignment keeps every repeat ('Creuse, Creuse, Creuse !' vs 'Creise, creuse, crève !')."""
    pw2 = _unify_into(tw, pw)
    tw2 = _unify_into(pw2, tw)
    return (pw if pw2 == pw else pw2), (tw if tw2 == tw else tw2)


def align(pw, tw):
    """difflib opcodes over word keys, with far single-word 'agreements' split off."""
    sm = difflib.SequenceMatcher(None, [key(w[2]) for w in pw], [key(w[2]) for w in tw], autojunk=False)
    ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" and i2 - i1 == 1 and abs(pw[i1][0] - tw[j1][0]) > FAR_S:
            tag = "replace"
        ops.append((tag, i1, i2, j1, j2))
    return ops


def word_sim(a, b):
    ka, kb = P.fr_key(a), P.fr_key(b)
    if not ka or not kb:
        return 0.0
    return 1.0 - P._dist(ka, kb) / max(len(ka), len(kb))


def sub_align(a, b, gap=SUB_GAP):
    """ROVER step inside one disputed run: DP over two word lists, substitution cost
    1 - sound similarity, gap cost `gap`. -> [(i | None, j | None)] in order."""
    n, m = len(a), len(b)
    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i * gap
    for j in range(1, m + 1):
        cost[0][j] = j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j - 1] + 1.0 - word_sim(a[i - 1], b[j - 1]),
                             cost[i - 1][j] + gap, cost[i][j - 1] + gap)
    out, i, j = [], n, m
    while i or j:
        if i and j and abs(cost[i][j] - (cost[i - 1][j - 1] + 1.0 - word_sim(a[i - 1], b[j - 1]))) < 1e-9:
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and abs(cost[i][j] - (cost[i - 1][j] + gap)) < 1e-9:
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, j - 1)); j -= 1
    return out[::-1]


def split_run(P_run, T_run):
    """A disputed run as sub-runs [(p_words, t_words)]. Short or same-length runs stay whole
    (a phrase-level choice: 'on part tout' vs 'partout'); longer unequal ones are sub-aligned
    so 'Matus !' meets 'Motus !' and the 'Euh... Euh...' around it is a turbo-only run."""
    if len(P_run) == len(T_run) or max(len(P_run), len(T_run)) <= PHRASE_MAX:
        return [(P_run, T_run)]
    runs, cur = [], None
    for i, j in sub_align([w[2] for w in P_run], [w[2] for w in T_run]):
        kind = "pair" if i is not None and j is not None else ("p" if j is None else "t")
        if kind == "pair" or cur is None or cur[0] != kind:
            cur = (kind, [], [])
            runs.append(cur)
        if i is not None:
            cur[1].append(P_run[i])
        if j is not None:
            cur[2].append(T_run[j])
    return [(a, b) for _, a, b in runs]


# ---------------------------------------------------------------- choosing

def side_score(words, names_table, names_keys, valid):
    """(names, valid share) of a run of display words."""
    ks = [key(w) for w in words]
    names = sum(1 for k in ks if k in names_keys)
    names += sum(1 for w in words if w[:1].isupper() and P.soundalike(w.strip(".,!?;:…"), names_table))
    ok = sum(1 for w, k in zip(words, ks) if k in names_keys or valid(w))
    return names, ok / max(1, len(ks))


def name_cover(words, names):
    """How many of `words` are inside a lexicon name; a multi-word name ('Anne Marie')
    covers all its words, longest name first."""
    seqs = sorted({tuple(key(x) for x in n.split()) for n in names} - {()}, key=len, reverse=True)
    glued = {"".join(q): len(q) for q in seqs}
    ks, i, n = [key(w) for w in words], 0, 0
    while i < len(ks):
        hit = next((q for q in seqs if tuple(ks[i:i + len(q)]) == q), None)
        if hit:
            n, i = n + len(hit), i + len(hit)
        else:
            n, i = n + glued.get(ks[i], 0), i + 1
    return n


def name_score(words, ctx):
    """Lexicon-name words of a run read with its neighbours (a name split by an agreed word
    still counts) + capitalised sound-alikes of a name."""
    seen = [w for w in (ctx.get("left"), *words, ctx.get("right")) if w]
    near = sum(1 for w in words if w[:1].isupper() and P.soundalike(w.strip(".,!?;:…"), ctx["names"]))
    return name_cover(seen, ctx.get("names_list", ())) + near


def tb_support(text, tb_text):
    if not tb_text:
        return 0.0
    a = [k for k in (key(w) for w in text.split()) if k]
    b = [k for k in (key(w) for w in tb_text.split()) if k]
    if not a:
        return 0.0
    # share of the run's words found, in order, inside the tiebreak text
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(a)


def same_form(p_words, t_words):
    """Two phrasings that sound almost alike ('Romain' / 'Romains', 'a' / 'à') differ in form,
    not in meaning: the tiebreak is not worth a re-decode for them."""
    a, b = " ".join(p_words), " ".join(t_words)
    ka, kb = P.fr_key(a.replace(" ", "")), P.fr_key(b.replace(" ", ""))
    if not ka or not kb:
        return ka == kb
    return 1.0 - P._dist(ka, kb) / max(len(ka), len(kb)) >= FORM_SIM


def tb_window(tb_text, left, right, max_words):
    """Tiebreak words between two anchor words (the turbo words around a disputed run):
    'soupe aux haricots, tu fais' with anchors 'aux' / 'tu' -> ['haricots,']. None unless
    exactly one left...right pair encloses 1..max_words words."""
    ws = glue_punct(tb_text.split())
    ks = [key(w) for w in ws]
    if not left or not right:
        return None
    kl, kr = key(left), key(right)
    hits = [(a, b) for a in range(len(ks)) if ks[a] == kl
            for b in range(a + 2, min(len(ks), a + max_words + 2)) if ks[b] == kr]
    hits = [(a, b) for a, b in hits if kr not in ks[a + 1:b]]  # nearest right anchor
    if len(hits) != 1:
        return None
    a, b = hits[0]
    return ws[a + 1:b]


def pick_side(p_words, t_words, ctx):
    """'p' or 't' (and why) for one disputed run with words on both sides; 'b' = the
    tiebreak's own words (ctx['tb_words'], set by this call)."""
    _, pv = side_score(p_words, ctx["names"], ctx["names_keys"], ctx["valid"])
    _, tv = side_score(t_words, ctx["names"], ctx["names_keys"], ctx["valid"])
    pn, tn = name_score(p_words, ctx), name_score(t_words, ctx)
    tb = ctx.get("tb_text") or ""
    win = None
    if ctx.get("tb_words") is not None and tb:
        win = tb_window(tb, ctx.get("left"), ctx.get("right"), max(len(p_words), len(t_words)) + 1)
        if win and name_score(win, ctx) > max(pn, tn):
            ctx["tb_words"] = win
            return "b", "tiebreak-name"
    if pn != tn:
        return ("p" if pn > tn else "t"), "lexicon"
    if win is not None:
        sp, st = tb_support(" ".join(p_words), tb), tb_support(" ".join(t_words), tb)
        if win and max(sp, st) < TB_MIN_SIM and side_score(win, ctx["names"], ctx["names_keys"],
                                                            ctx["valid"])[1] == 1.0:
            ctx["tb_words"] = win
            return "b", "tiebreak-words"
    if abs(pv - tv) >= 0.34 or (pv < 1.0 or tv < 1.0) and pv != tv:
        return ("p" if pv > tv else "t"), "valid"
    probs, tp = ctx.get("probs"), ctx.get("t_prob")
    if probs and tp is not None and tp >= probs[0] and tv >= pv and not _coined_only_in(p_words, t_words):
        return "t", "prob-high"
    tb = ctx.get("tb_text") or ""
    if tb:
        sp, st = tb_support(" ".join(p_words), tb), tb_support(" ".join(t_words), tb)
        if max(sp, st) >= TB_MIN_SIM and abs(sp - st) >= TB_MARGIN:
            return ("p" if sp > st else "t"), "tiebreak"
    chooser = ctx.get("chooser")
    if chooser and not same_form(p_words, t_words):
        side = chooser(" ".join(p_words), " ".join(t_words), ctx.get("before", ""), ctx.get("after", ""))
        if side in ("p", "t"):
            return side, "llm"
    fb = ctx.get("fallback", "p")
    if fb == "t" and probs and tp is not None and tp < probs[1]:
        return "p", "prob-low"
    return fb, {"p": "parakeet", "t": "turbo"}[fb]


def _coined_only_in(p_words, t_words):
    """Parakeet heard a coined word turbo did not: never overruled by
    turbo's own confidence."""
    has = lambda ws: any(coined(x) for w in ws for x in spell_parts(w))  # noqa: E731
    return has(p_words) and not has(t_words)


def undecided(p_words, t_words, ctx):
    """True when pick_side would fall back for lack of evidence: same names, same validity,
    no tiebreak opinion."""
    return pick_side(p_words, t_words, dict(ctx, chooser=None, fallback="p", tb_words=None,
                                            probs=None))[1] == "parakeet"


def keep_turbo_only(t_words, ctx, t0=None, t1=None, witnessed=True):
    """witnessed: parakeet heard words in the same turbo cue (turbo fallback: a whole cue
    only turbo heard needs more than VAD speech - crowd noise counts as speech)."""
    tb = ctx.get("tb_text") or ""
    if tb and tb_support(" ".join(t_words), tb) >= 0.75:
        return True, "tiebreak"
    if _loops(t_words):
        return False, "loop"
    probs, tp = ctx.get("probs"), ctx.get("t_prob")
    if probs and tp is not None and tp < probs[1]:
        return False, "prob-low"
    if ctx.get("fallback") == "t" and ctx.get("vad") is not None and t0 is not None:
        speech = P.speech_share(ctx["vad"], t0, t1)
        if speech < SPEECH_MIN:
            return False, "vad-silence"
        if witnessed:
            return True, "vad-speech"
    _, v = side_score(t_words, ctx["names"], ctx["names_keys"], ctx["valid"])
    return (v == 1.0 and len(t_words) <= TURBO_ONLY_MAX), "valid-short" if v == 1.0 else "invalid"


def _loops(words):
    ks = [key(w) for w in words]
    return any(ks[i:i + 2] == ks[i + 2:i + 4] == ks[i + 4:i + 6] for i in range(max(0, len(ks) - 5))) or \
        any(len(set(ks[i:i + 4])) == 1 for i in range(max(0, len(ks) - 3)))


# ---------------------------------------------------------------- vote

def vote(turbo_segments, ultra_segments, valid, names_table=None, names_keys=(), tb_texts=None,
         fallback="p", vad=None, chooser=None, tb_words=False, probs=None):
    """-> (segments [{start, end, text, sources}], stats). tb_texts: [(start, end, text)] of tiebreak
    re-decodes over disputed spans (empty: no tiebreak). fallback: side an undecided dispute goes
    to ('p' parakeet, 't' turbo). vad: speech regions [[s, e]] (turbo fallback keeps turbo-only
    words only over speech). chooser(p_text, t_text, before, after) -> 'p' | 't' | None.
    tb_words: a tiebreak that backs neither side may supply its own (valid) words.
    probs: (hi, lo) whisper word-probability thresholds (turbo segments with `words`): a turbo
    run at least hi sure beats a tiebreak backing parakeet (not names, validity or a parakeet
    coined word); one below lo loses the turbo fallback and is not kept turbo-only. None = off.
    stats["undecided"]: disputes with no evidence either way, before the chooser/fallback
    ({start, end, p, t, both_valid, same_form}) - the A2 tiebreak candidates."""
    if fallback not in ("p", "t"):
        raise ValueError(f"fallback must be 'p' or 't', not {fallback!r}")
    pw, tw = unify_repeats(parakeet_words(ultra_segments), turbo_words(turbo_segments))
    ctx = {"names": names_table or {}, "names_keys": {key(n) for n in names_keys},
           "names_list": list(names_keys), "valid": valid,
           "fallback": fallback, "vad": vad, "chooser": chooser, "probs": probs}
    use_tb_words = tb_words
    tb_texts = tb_texts or []
    voted = []  # (start, end, word, slot, source)  start/end None = turbo-only (no parakeet time)
    st = {"agree": 0, "p": 0, "t": 0, "p_only": 0, "t_only_kept": 0, "t_only_dropped": 0, "why": {},
          "undecided": []}

    def tb_for(t0, t1):
        hits = [x[2] for x in tb_texts if x[0] - 0.5 <= t1 and t0 <= x[1] + 0.5]
        return " ".join(hits)

    def slot_near(i):  # turbo slot for parakeet word i: from the nearest aligned turbo word
        return nearest[i]

    def context(slot, j_after):  # ~2 cues each side: what the vote kept so far, turbo after
        before = [v[2] for v in voted if v[3] >= slot - 2][-CTX_WORDS:]
        after = [w[2] for w in tw[j_after:] if w[3] <= slot + 2][:CTX_WORDS]
        return " ".join(before), " ".join(after)

    def decide(P_sub, T_sub, i0, j_after):
        t0 = min([w[0] for w in P_sub + T_sub])
        t1 = max([w[1] for w in P_sub + T_sub])
        ctx["tb_text"] = tb_for(t0, t1)
        ctx["t_prob"] = run_prob(T_sub)
        if P_sub and T_sub:
            pws, tws = [w[2] for w in P_sub], [w[2] for w in T_sub]
            j0 = j_after - len(T_sub)
            ctx["left"] = tw[j0 - 1][2] if j0 > 0 else None
            ctx["right"] = tw[j_after][2] if j_after < len(tw) else None
            if undecided(pws, tws, ctx):
                _, pv = side_score(pws, ctx["names"], ctx["names_keys"], valid)
                st["undecided"].append({"start": round(P_sub[0][0], 3), "end": round(P_sub[-1][1], 3),
                                        "p": " ".join(pws),
                                        "t": " ".join(tws), "both_valid": pv == 1.0,
                                        "same_form": same_form(pws, tws)})
            if chooser:
                ctx["before"], ctx["after"] = context(T_sub[0][3], j_after)
            ctx["tb_words"] = [] if use_tb_words else None
            side, why = pick_side(pws, tws, ctx)
            st["why"][why] = st["why"].get(why, 0) + 1
            if side == "b":  # the tiebreak's words, laid over the parakeet time of the run
                ps, pe, bw = P_sub[0][0], P_sub[-1][1], ctx["tb_words"]
                voted.extend([(ps + (pe - ps) * k / len(bw), ps + (pe - ps) * (k + 1) / len(bw), w,
                               T_sub[0][3], "tb") for k, w in enumerate(bw)])
                st["b"] = st.get("b", 0) + 1
                st.setdefault("tb_words", []).append({"p": " ".join(pws), "t": " ".join(tws), "tb": " ".join(bw)})
            elif side == "p":
                slot = T_sub[0][3]
                voted.extend([(a[0], a[1], a[2], slot, "p") for a in P_sub])
                st["p"] += 1
            else:  # turbo words, laid over the parakeet time of the run
                ps, pe = P_sub[0][0], P_sub[-1][1]
                n = len(T_sub)
                voted.extend([(ps + (pe - ps) * k / n, ps + (pe - ps) * (k + 1) / n, b[2], b[3], "t")
                          for k, b in enumerate(T_sub)])
                st["t"] += 1
        elif P_sub:
            voted.extend([(a[0], a[1], a[2], slot_near(i0 + k), "p_only") for k, a in enumerate(P_sub)])
            st["p_only"] += len(P_sub)
        else:
            keep, why = keep_turbo_only([w[2] for w in T_sub], ctx, t0, t1,
                                        witnessed=T_sub[0][3] in p_slots)
            st["why"]["t_only_" + why] = st["why"].get("t_only_" + why, 0) + 1
            if keep:
                voted.extend([(None, None, b[2], b[3], "t_only") for b in T_sub])
                st["t_only_kept"] += len(T_sub)
            else:
                st["t_only_dropped"] += len(T_sub)

    ops = align(pw, tw)
    nearest = [None] * len(pw)
    last_slot = tw[0][3] if tw else 0
    for tag, i1, i2, j1, j2 in ops:
        for k, i in enumerate(range(i1, i2)):
            if tag in ("equal", "replace") and j2 > j1:
                last_slot = tw[min(j2 - 1, j1 + k)][3]
            nearest[i] = last_slot
        if j2 > j1:
            last_slot = tw[j2 - 1][3]

    p_slots = set(nearest)
    for tag, i1, i2, j1, j2 in ops:
        P_run, T_run = pw[i1:i2], tw[j1:j2]
        if tag == "equal":
            for a, b in zip(P_run, T_run):  # parakeet time, turbo display (punctuation, case)
                voted.append((a[0], a[1], b[2], b[3], "agree"))
            st["agree"] += len(P_run)
            continue
        for P_sub, T_sub in split_run(P_run, T_run):
            j_after = (j1 + tw[j1:j2].index(T_sub[-1]) + 1) if T_sub else j1
            decide(P_sub, T_sub, i1 + pw[i1:i2].index(P_sub[0]) if P_sub else i1, j_after)
    return slots(voted, turbo_segments), st


def tiebreak_spans(undecided_runs, have=(), pad=TB_PAD_S):
    """A2: extra tiebreak spans [(start, end)] for undecided disputes where both phrasings are
    valid French but differ in meaning; runs already inside a span in `have` are skipped,
    overlapping ones merged."""
    want = sorted((max(0.0, u["start"] - pad), u["end"] + pad) for u in undecided_runs
                  if u["both_valid"] and not u["same_form"]
                  and not any(a <= u["start"] and u["end"] <= b for a, b in have))
    out = []
    for a, b in want:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(round(a, 3), round(b, 3)) for a, b in out]


def slots(voted, turbo_segments):
    """Group voted words by turbo slot; split off far parakeet-only runs; time from parakeet."""
    groups = []
    for v in voted:
        slot = v[3]
        g = groups[-1] if groups else None
        timed = v[0] is not None
        far = (g is not None and timed and g["last"] is not None and v[0] - g["last"] > OWN_SLOT_GAP_S
               and (v[4] == "p_only" or g["src"] == {"p_only"}))
        if g is None or g["slot"] != slot or far:
            g = {"slot": slot, "words": [], "start": None, "end": None, "last": None, "src": set()}
            groups.append(g)
        g["words"].append(v[2])
        g["src"].add(v[4])
        if timed:
            g["start"] = v[0] if g["start"] is None else g["start"]
            g["end"] = v[1]
            g["last"] = v[1]
    out = []
    for g in groups:
        ts = turbo_segments[g["slot"]]
        start = g["start"] if g["start"] is not None else float(ts["start"])
        end = g["end"] if g["end"] is not None else float(ts["end"])
        if end <= start:
            end = start + 0.5
        out.append({"start": round(start, 3), "end": round(end, 3), "text": " ".join(g["words"]),
                    "sources": sorted(g["src"])})
    return out


# ---------------------------------------------------------------- word validity

def spell_parts(w):
    """'D'oublier,' -> ['d', 'oublier']: lowercase pieces the spellchecker can judge."""
    return [x for x in re.split(r"['’\-]", re.sub(r"[^\w'’\-]", "", w.lower())) if x]


def coined(piece, stems=None):
    stems = COINED_STEMS if stems is None else stems
    return bool(stems) and P.fold(piece).startswith(tuple(stems))


def validity(turbo_segments, ultra_segments, spell=None, extra=()):
    """valid(display word): both engines produced it somewhere in the episode (two
    independent witnesses for the spelling), it is in `extra` (lexicon), or every piece is
    a word of the language per `spell` ({piece: bool} from spellcheck.check; None = vocabulary only)
    or a coined show word (COINED_STEMS)."""
    tk = {key(w) for s in turbo_segments for w in s["text"].split()}
    pk = {key(w) for s in ultra_segments for w in s["text"].split()}
    good = (tk & pk) | {key(w) for w in extra}
    spell = spell or {}

    def valid(w):
        if key(w) in good:
            return True
        ps = spell_parts(w)
        return bool(ps) and all(spell.get(x) or len(x) == 1 or coined(x) for x in ps)
    return valid


def spell_words(turbo_segments, ultra_segments):
    """Every lowercase piece the vote may ask about (to batch the spellchecker once)."""
    return sorted({x for s in list(turbo_segments) + list(ultra_segments)
                   for w in s["text"].split() for x in spell_parts(w)})
