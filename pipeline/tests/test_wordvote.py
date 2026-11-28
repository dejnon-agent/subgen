"""Tests for wordvote.py (word-level parakeet + turbo vote).
Run: cd experiments && <mlx-venv>/bin/python -m unittest test_wordvote"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import precision as P  # noqa: E402
import wordvote as WV  # noqa: E402

WV.COINED_STEMS = ("zorbak",)  # test vocabulary: an invented coined stem


def U(*sents):
    """U((0.0, 'Bonjour les amis.'), ...) -> parakeet sentences, words 0.3 s apart."""
    out = []
    for t0, text in sents:
        ws = [[round(t0 + 0.3 * i, 2), round(t0 + 0.3 * i + 0.25, 2), w] for i, w in enumerate(text.split())]
        out.append({"start": ws[0][0], "end": ws[-1][1], "text": text, "words": ws})
    return out


def T(*segs):
    return [{"start": s, "end": e, "text": t} for s, e, t in segs]


VALID = {"bonjour", "les", "amis", "il", "faut", "prevenir", "notre", "chef", "non", "des", "romains",
         "general", "ils", "ont", "arrete", "le", "combat", "allez", "on", "y", "va", "vite", "oui", "mon"}


def valid(w):
    return WV.key(w) in VALID


class WordVoteTest(unittest.TestCase):
    names = ["Cassivellaunos", "Motus", "Romains"]
    table = P.soundalike_table(names)

    def run_vote(self, turbo, ultra, tb=None):
        return WV.vote(turbo, ultra, valid, self.table, self.names, tb)

    def test_agreement_keeps_turbo_display_and_parakeet_time(self):
        segs, st = self.run_vote(T((0.5, 2.5, "Bonjour, les amis !")), U((1.0, "bonjour les amis")))
        self.assertEqual(segs[0]["text"], "Bonjour, les amis !")
        self.assertEqual(segs[0]["start"], 1.0)
        self.assertAlmostEqual(segs[0]["end"], 1.85, places=2)
        self.assertEqual(st["agree"], 3)

    def test_disagreement_prefers_valid_french(self):
        segs, st = self.run_vote(T((0.0, 2.0, "Non, des roraux.")), U((0.0, "Non, des Romains.")))
        self.assertEqual(segs[0]["text"], "Non, des Romains.")
        segs, _ = self.run_vote(T((0.0, 2.0, "Non, des Romains.")), U((0.0, "Non, des rorous.")))
        self.assertEqual(segs[0]["text"], "Non, des Romains.")

    def test_lexicon_name_wins(self):
        segs, st = self.run_vote(T((0.0, 3.0, "Général Motus, ils ont arrêté.")),
                                 U((0.0, "Général Bottus, ils ont arrêté.")))
        self.assertIn("Motus", segs[0]["text"])
        self.assertEqual(st["why"].get("lexicon"), 1)

    def test_tie_goes_to_parakeet_unless_tiebreak_backs_turbo(self):
        turbo, ultra = T((0.0, 2.0, "Allez on y va")), U((0.0, "Allez mon y va"))
        self.assertEqual(self.run_vote(turbo, ultra)[0][0]["text"], "Allez mon y va")
        segs, st = self.run_vote(turbo, ultra, tb=[(0.0, 2.0, "Allez, on y va !")])
        self.assertEqual(segs[0]["text"], "Allez on y va")
        self.assertEqual(st["why"].get("tiebreak"), 1)

    def test_parakeet_only_words_kept_turbo_only_need_support(self):
        segs, st = self.run_vote(T((0.0, 2.0, "Il faut prévenir notre chef.")),
                                 U((0.0, "Il faut vite prévenir notre chef.")))
        self.assertEqual(segs[0]["text"], "Il faut vite prévenir notre chef.")
        segs, st = self.run_vote(T((0.0, 2.0, "Il faut prévenir xqzt blorf notre chef.")),
                                 U((0.0, "Il faut prévenir notre chef.")))
        self.assertNotIn("xqzt", segs[0]["text"])
        self.assertEqual(st["t_only_dropped"], 2)

    def test_turbo_slots_stay_apart_and_far_parakeet_run_gets_own_slot(self):
        turbo = T((0.0, 1.0, "Oui !"), (1.2, 2.0, "Non !"))
        ultra = U((0.0, "Oui !"), (1.2, "Non !"), (8.0, "Le combat"))
        segs, _ = self.run_vote(turbo, ultra)
        self.assertEqual([s["text"] for s in segs], ["Oui !", "Non !", "Le combat"])
        self.assertEqual(segs[2]["start"], 8.0)

    def test_long_unequal_run_is_sub_aligned(self):
        pairs = WV.sub_align(["Ah", "Matus", "!"], ["Euh...", "Euh...", "Euh...", "Motus", "!"])
        self.assertIn((1, 3), pairs)  # Matus meets Motus
        segs, st = self.run_vote(T((0.0, 3.0, "Euh... Euh... Euh... Motus !")), U((0.0, "Ah Matus !")))
        self.assertIn("Motus", segs[0]["text"])
        self.assertNotIn("Matus", segs[0]["text"])

    def test_validity_needs_both_engines_or_the_spellchecker(self):
        v = WV.validity(T((0, 1, "bonjour roraux")), U((0, "bonjour Romains")), extra=["Motus"])
        self.assertTrue(v("Bonjour,"))
        self.assertTrue(v("Motus"))
        self.assertFalse(v("roraux"))
        v = WV.validity([], [], spell={"oublier": True, "roraux": False})
        self.assertTrue(v("d'oublier,"))
        self.assertFalse(v("roraux"))
        self.assertEqual(WV.spell_parts("D'oublier,"), ["d", "oublier"])

    # the macOS French spellchecker rejects every coined zorbak word but 'zorbaks'
    MAC_SPELL = {"il": True, "a": True, "c": True, "est": True, "comme": True, "me": True, "nous": True, "bonheur": True, "trompe": True,
                 "zorbak": False, "zorbake": False, "zorbaker": False, "zorbac": False}

    def test_coined_zorbak_words_are_valid(self):
        v = WV.validity([], [], spell=self.MAC_SPELL)
        for w in ("zorbak", "Zorbaké,", "zorbaker.", "Zorbakette", "zorbakons-nous",
                  "d'zorbaker", "Zorbak-Bonheur"):
            self.assertTrue(v(w), w)
        self.assertFalse(v("Zorbac"))  # a garbled spelling stays invalid
        self.assertFalse(v("zorbak-roraux"))  # every other piece still needs the spellchecker

    def test_spellchecker_does_not_tilt_a_dispute_against_zorbak(self):
        turbo, ultra = T((0.0, 3.0, "Comme c'est zorbak !")), U((1.0, "Comme c'est trompe !"))
        v = WV.validity(turbo, ultra, spell=self.MAC_SPELL)
        segs, _ = WV.vote(turbo, ultra, v, fallback="t")
        self.assertIn("zorbak", segs[0]["text"])
        self.assertNotIn("trompe", segs[0]["text"])



class LadderWordVoteTest(unittest.TestCase):
    """--vote word / word-notb through run_ladder with the fake engines of test_ladder."""

    def run_mode(self, vote):
        import json
        import tempfile
        import ladder as LD
        import run_ab_engine as R
        import test_ladder as TL
        tmp = Path(tempfile.mkdtemp(prefix="wordvote_test_"))
        out = tmp / "out"
        out.mkdir()
        src = tmp / "ep.mkv"
        src.write_bytes(b"x" * 100)
        fake = TL.Fake(tmp)
        LD.run_ladder([LD.Ep("ep", src, out)], [1, 2, 3], R, fake, log=lambda *_: None,
                      rules_loader=lambda: ([], "lex-1"), lexicon_loader=lambda: {}, vote=vote,
                      spell=lambda ws: {w: True for w in ws})
        m = json.loads((out / "ep.ab-engine.passes.json").read_text())
        return fake, [x for x in m["passes"] if x["pass"] == 3][0], R.parse_srt(out / "ep.ab-engine.fr.srt")

    def test_word_notb_runs_no_tiebreak_model(self):
        fake, p3, cues = self.run_mode("word-notb")
        self.assertFalse([c for c in fake.calls if c[0] in ("lv3p", "turbop")])
        self.assertTrue(p3["accepted"])
        self.assertEqual(p3["word_vote"]["mode"], "word-notb")
        self.assertTrue(cues)

    def test_word_runs_only_the_large_v3_tiebreak(self):
        fake, p3, _ = self.run_mode("word")
        keys = {c[0] for c in fake.calls}
        self.assertNotIn("turbop", keys)
        self.assertGreater(p3["word_vote"]["agree"], 0)

    def test_unknown_mode_refused(self):
        import ladder as LD
        with self.assertRaises(ValueError):
            LD.run_ladder([], [1], None, None, vote="sentence")



class TurboFallbackTest(unittest.TestCase):
    """A1: undecided disputes go to turbo, timing stays parakeet's; one-sided runs."""
    names = ["Motus"]
    table = P.soundalike_table(names)

    def run_vote(self, turbo, ultra, **kw):
        return WV.vote(turbo, ultra, valid, self.table, self.names, **kw)

    def test_undecided_dispute_goes_to_turbo_with_parakeet_time(self):
        turbo, ultra = T((0.0, 3.0, "Allez on y va")), U((1.0, "Allez mon y va"))
        segs, st = self.run_vote(turbo, ultra, fallback="t")
        self.assertEqual(segs[0]["text"], "Allez on y va")
        self.assertEqual(segs[0]["start"], 1.0)  # parakeet onset, not turbo's 0.0
        self.assertEqual(st["why"], {"turbo": 1})
        self.assertEqual(len(st["undecided"]), 1)
        # default stays parakeet
        self.assertEqual(self.run_vote(turbo, ultra)[0][0]["text"], "Allez mon y va")

    def test_evidence_still_beats_the_fallback(self):
        segs, _ = self.run_vote(T((0.0, 2.0, "Non, des roraux.")), U((0.0, "Non, des Romains.")), fallback="t")
        self.assertEqual(segs[0]["text"], "Non, des Romains.")

    def test_turbo_only_words_need_vad_speech(self):
        turbo = T((0.0, 3.0, "Il faut prévenir notre chef vite"))
        ultra = U((0.0, "Il faut prévenir notre chef"))
        segs, st = self.run_vote(turbo, ultra, fallback="t", vad=[[0.0, 1.0]])  # silence at the end
        self.assertNotIn("vite", segs[0]["text"])
        self.assertEqual(st["why"].get("t_only_vad-silence"), 1)
        segs, _ = self.run_vote(turbo, ultra, fallback="t", vad=[[0.0, 3.0]])
        self.assertIn("vite", segs[0]["text"])

    def test_whole_turbo_only_cue_needs_more_than_vad(self):
        turbo = T((0.0, 1.0, "Oui !"), (5.0, 6.0, "xqzt blorf"))
        segs, st = self.run_vote(turbo, U((0.0, "Oui !")), fallback="t", vad=[[0.0, 7.0]])
        self.assertEqual([s["text"] for s in segs], ["Oui !"])  # crowd noise: VAD speech, no witness

    def test_parakeet_only_words_kept_when_turbo_has_nothing(self):
        segs, st = self.run_vote(T((0.0, 1.0, "Oui !")), U((0.0, "Oui !"), (5.0, "Le combat")),
                                 fallback="t", vad=[])
        self.assertEqual([s["text"] for s in segs], ["Oui !", "Le combat"])
        self.assertEqual(st["p_only"], 2)

    def test_bad_fallback_refused(self):
        with self.assertRaises(ValueError):
            self.run_vote(T((0, 1, "Oui")), U((0, "Oui")), fallback="x")


class WiderTiebreakTest(unittest.TestCase):
    def test_same_form_vs_meaning(self):
        self.assertTrue(WV.same_form(["Romain"], ["Romains"]))
        self.assertFalse(WV.same_form(["animaux"], ["haricots"]))

    def test_tiebreak_spans_only_meaning_disputes_between_valid_words(self):
        und = [{"start": 1.0, "end": 1.5, "both_valid": True, "same_form": False},   # wanted
               {"start": 1.6, "end": 2.0, "both_valid": True, "same_form": False},   # merged with it
               {"start": 5.0, "end": 5.5, "both_valid": True, "same_form": True},    # form only
               {"start": 8.0, "end": 8.5, "both_valid": False, "same_form": False},  # not both valid
               {"start": 10.0, "end": 10.5, "both_valid": True, "same_form": False}]  # already covered
        self.assertEqual(WV.tiebreak_spans(und, have=[(9.0, 11.0)]), [(0.7, 2.3)])


class ChooserTest(unittest.TestCase):
    """A3: the chooser may only pick one of the candidates, never write text."""

    def test_vote_output_is_one_of_the_candidates(self):
        turbo, ultra = T((0.0, 3.0, "une soupe aux haricots")), U((0.0, "une soupe aux animaux"))
        for pick in ("p", "t"):
            segs, st = WV.vote(turbo, ultra, lambda w: True, fallback="t", chooser=lambda *a, p=pick: p)
            self.assertEqual(segs[0]["text"], {"p": "une soupe aux animaux", "t": "une soupe aux haricots"}[pick])
            self.assertEqual(st["why"], {"llm": 1})
        # garbage / free text from the chooser = no opinion -> fallback
        segs, st = WV.vote(turbo, ultra, lambda w: True, fallback="t", chooser=lambda *a: "soupe aux carottes")
        self.assertEqual(segs[0]["text"], "une soupe aux haricots")
        self.assertEqual(st["why"], {"turbo": 1})


class LadderTurboFallbackTest(LadderWordVoteTest):
    def test_new_modes_run_through_the_ladder(self):
        for mode in ("word-turbofb", "word-turbofb-tb"):
            fake, p3, cues = self.run_mode(mode)
            self.assertTrue(p3["accepted"], mode)
            self.assertEqual(p3["word_vote"]["mode"], mode)
            self.assertNotIn("turbop", {c[0] for c in fake.calls})
            self.assertTrue(cues)


class TiebreakWordsTest(unittest.TestCase):
    def test_tiebreak_backing_neither_side_supplies_its_words(self):
        ok = {"pour", "la", "soupe", "aux", "animaux", "haricots", "tu", "fais"}
        v = lambda w: WV.key(w) in ok  # noqa: E731
        turbo = T((0.0, 3.0, "Pour la soupe aux alécos, tu fais"))
        ultra = U((0.0, "Pour la soupe aux animaux, tu fais"))
        tb = [(0.0, 3.0, "Pour la soupe aux haricots, tu fais chauffer")]
        segs, st = WV.vote(turbo, ultra, v, tb_texts=tb, fallback="t", tb_words=True)
        self.assertEqual(segs[0]["text"], "Pour la soupe aux haricots, tu fais")
        self.assertEqual(st["why"], {"tiebreak-words": 1})
        segs, _ = WV.vote(turbo, ultra, v, tb_texts=tb)  # off by default: validity picks parakeet
        self.assertIn("animaux", segs[0]["text"])

    def test_tb_window(self):
        self.assertEqual(WV.tb_window("la soupe aux haricots, tu fais", "aux", "tu", 2), ["haricots,"])
        self.assertIsNone(WV.tb_window("aux a tu aux b tu", "aux", "tu", 2))  # two pairs: ambiguous
        self.assertEqual(WV.tb_window("aux haricots, tu fais et tu", "aux", "tu", 2), ["haricots,"])
        self.assertIsNone(WV.tb_window("aux tu", "aux", "tu", 2))           # empty


class RepeatTest(unittest.TestCase):
    """Chants and songs: 'Creuse ! Creuse ! Creuse !' must not collapse."""
    ok = {"creuse", "creve", "allez", "oh"}

    def v(self, w):
        return WV.key(w) in self.ok

    def test_same_count_repeat_is_an_agreement(self):
        turbo = T((0.0, 3.0, "Creuse, Creuse, Creuse !"))
        ultra = U((0.5, "Creise, creuse, crève !"))
        tb = [(0.0, 3.0, "Ca y est, ça y est, ça y est !")]
        segs, st = WV.vote(turbo, ultra, self.v, tb_texts=tb, fallback="t", tb_words=True)
        self.assertEqual(segs[0]["text"], "Creuse, Creuse, Creuse !")
        self.assertEqual(st["agree"], 3)

    def test_parakeet_repeat_fixes_turbo_soundalikes(self):
        segs, st = WV.vote(T((0.0, 3.0, "Creuse, creise, crève !")), U((0.5, "creuse creuse creuse")),
                           self.v, fallback="t")
        self.assertEqual(WV.key(segs[0]["text"].replace(" ", "")), "creusecreusecreuse")
        self.assertTrue(segs[0]["text"].endswith("!"))

    def test_different_count_is_left_to_the_vote(self):
        pw = WV.parakeet_words(U((0.5, "Creuse crève")))
        tw = WV.turbo_words(T((0.0, 3.0, "Creuse, Creuse, Creuse !")))
        self.assertEqual(WV.unify_repeats(pw, tw), (pw, tw))

    def test_unrelated_words_are_not_rewritten(self):
        pw = WV.parakeet_words(U((0.5, "Allez, oh, allez")))
        tw = WV.turbo_words(T((0.0, 3.0, "Creuse, Creuse, Creuse !")))
        self.assertEqual(WV.unify_repeats(pw, tw), (pw, tw))

    def test_tb_support_ignores_punctuation_tokens(self):
        self.assertEqual(WV.tb_support("crève !", "Ca y est, ça y est !"), 0.0)


class NameLexiconTest(unittest.TestCase):
    """A known (multi-word) name beats a non-name, from either engine or the tiebreak."""
    names = ["Zorbak", "Zorbak coquet", "Valdoria"]
    table = P.soundalike_table(names)
    ok = {"le", "zorbak", "coquille", "coquet", "arrive", "caca"}

    def v(self, w):
        return WV.key(w) in self.ok

    def test_multi_word_name_on_one_side_wins(self):
        segs, st = WV.vote(T((0.0, 2.0, "Le Zorbak coquet arrive !")), U((0.0, "Le zorbak coquille arrive.")),
                           self.v, self.table, self.names)
        self.assertEqual(segs[0]["text"], "Le Zorbak coquet arrive !")
        self.assertEqual(st["why"], {"lexicon": 1})
        segs, _ = WV.vote(T((0.0, 2.0, "Le Zorbak coquille arrive !")), U((0.0, "Le zorbak coquet arrive.")),
                          self.v, self.table, self.names, fallback="t")
        self.assertIn("coquet", segs[0]["text"])

    def test_tiebreak_name_beats_both_non_names(self):
        tb = [(0.0, 2.0, "Le Zorbak coquet arrive !")]
        segs, st = WV.vote(T((0.0, 2.0, "Le zorbac caca arrive !")), U((0.0, "Le zorbak coquille arrive.")),
                           self.v, self.table, self.names, tb, fallback="t", tb_words=True)
        self.assertEqual(segs[0]["text"], "Le Zorbak coquet arrive !")
        self.assertEqual(st["why"], {"tiebreak-name": 1})

    def test_name_split_by_an_agreed_word_still_counts(self):
        tb = [(0.0, 2.0, "Le Zorbak coquet arrive !")]
        segs, st = WV.vote(T((0.0, 2.0, "Le Zorbak caca arrive !")), U((0.0, "Le zorbak coquille arrive.")),
                           self.v, self.table, self.names, tb, fallback="t", tb_words=True)
        self.assertIn("coquet", segs[0]["text"])

    def test_name_cover(self):
        self.assertEqual(WV.name_cover(["Le", "Zorbak", "coquet,"], self.names), 2)
        self.assertEqual(WV.name_cover(["Le", "Zorbak", "coquille"], self.names), 1)
        self.assertEqual(WV.name_cover(["coquet"], self.names), 0)



def TW(*segs):
    """Turbo segments with whisper word probabilities: TW((0, 2, [('Allez', .9), ('on', .3)]))."""
    out = []
    for s, e, ws in segs:
        n = len(ws)
        words = [[s + (e - s) * k / n, s + (e - s) * (k + 1) / n, " " + w, p] for k, (w, p) in enumerate(ws)]
        out.append({"start": s, "end": e, "text": " ".join(w for w, _ in ws), "words": words})
    return out


class WordProbTest(unittest.TestCase):
    """Whisper word probability as a vote weight (probs=(hi, lo))."""
    names = ["Motus"]
    table = P.soundalike_table(names)
    PR = (0.85, 0.4)

    def run_vote(self, turbo, ultra, **kw):
        return WV.vote(turbo, ultra, valid, self.table, self.names, **kw)

    def test_turbo_words_carry_probability_matched_by_key(self):
        tw = WV.turbo_words(TW((0.0, 2.0, [("Allez", 0.9), ("on", 0.3), ("!", 0.8)])))
        self.assertEqual([(w[2], w[4]) for w in tw], [("Allez", 0.9), ("on !", 0.3)])
        seg = TW((0.0, 2.0, [("Allez", 0.9), ("on", 0.3)]))[0]
        seg["text"] = "Allez donc"  # cleanup rewrote a word: unknown, not guessed
        self.assertEqual([w[4] for w in WV.turbo_words([seg])], [0.9, None])
        self.assertEqual([w[4] for w in WV.turbo_words(T((0.0, 1.0, "Oui")))], [None])

    def test_probabilities_ride_over_from_a_word_timestamp_decode(self):
        plain = T((0.0, 2.0, "Allez on y va"), (3.0, 4.0, "Oui"))
        wt = TW((0.1, 2.2, [("Allez", 0.9), ("on", 0.3), ("y", 0.8), ("vas", 0.7)]), (2.9, 4.1, [("Oui", 0.6)]))
        segs = WV.attach_probs(plain, wt)
        self.assertEqual([w[4] for w in WV.turbo_words(segs)], [0.9, 0.3, 0.8, None, 0.6])
        self.assertNotIn("words", plain[0])  # input untouched

    def test_sure_turbo_beats_a_tiebreak_backing_parakeet(self):
        turbo = TW((0.0, 2.0, [("Allez", .99), ("on", .95), ("y", .99), ("va", .99)]))
        ultra, tb = U((0.0, "Allez mon y va")), [(0.0, 2.0, "Allez mon y va")]
        self.assertEqual(self.run_vote(turbo, ultra, tb_texts=tb, fallback="t")[0][0]["text"], "Allez mon y va")
        segs, st = self.run_vote(turbo, ultra, tb_texts=tb, fallback="t", probs=self.PR)
        self.assertEqual(segs[0]["text"], "Allez on y va")
        self.assertEqual(st["why"].get("prob-high"), 1)

    def test_unsure_turbo_loses_the_fallback(self):
        turbo = TW((0.0, 2.0, [("Allez", .99), ("on", .2), ("y", .99), ("va", .99)]))
        ultra = U((0.0, "Allez mon y va"))
        self.assertEqual(self.run_vote(turbo, ultra, fallback="t")[0][0]["text"], "Allez on y va")
        segs, st = self.run_vote(turbo, ultra, fallback="t", probs=self.PR)
        self.assertEqual(segs[0]["text"], "Allez mon y va")
        self.assertEqual(st["why"].get("prob-low"), 1)

    def test_tiebreak_still_rescues_an_unsure_turbo(self):
        turbo = TW((0.0, 2.0, [("Allez", .99), ("on", .2), ("y", .99), ("va", .99)]))
        segs, _ = self.run_vote(turbo, U((0.0, "Allez mon y va")), tb_texts=[(0.0, 2.0, "Allez on y va")],
                                fallback="t", probs=self.PR)
        self.assertEqual(segs[0]["text"], "Allez on y va")

    def test_sure_turbo_does_not_beat_lexicon_or_validity(self):
        turbo = TW((0.0, 2.0, [("Non,", .99), ("des", .99), ("roraux.", .99)]))
        segs, _ = self.run_vote(turbo, U((0.0, "Non, des Romains.")), fallback="t", probs=self.PR)
        self.assertEqual(segs[0]["text"], "Non, des Romains.")
        turbo = TW((0.0, 2.0, [("Général", .99), ("Bottus,", .99), ("ils", .99)]))
        segs, _ = self.run_vote(turbo, U((0.0, "Général Motus, ils")), fallback="t", probs=self.PR)
        self.assertIn("Motus", segs[0]["text"])

    def test_sure_turbo_does_not_replace_a_parakeet_zorbak(self):
        turbo = TW((0.0, 2.0, [("Comme", .99), ("c'est", .99), ("trompe", .99)]))
        ultra = U((0.0, "Comme c'est zorbak"))
        v = WV.validity(turbo, ultra, spell=WordVoteTest.MAC_SPELL)
        segs, _ = WV.vote(turbo, ultra, v, tb_texts=[(0.0, 2.0, "Comme c'est zorbak")],
                          fallback="t", probs=self.PR)
        self.assertIn("zorbak", segs[0]["text"])

    def test_unsure_turbo_only_words_are_dropped(self):
        turbo = TW((0.0, 3.0, [("Il", .9), ("faut", .9), ("prévenir", .9), ("notre", .9), ("chef", .9),
                               ("vite", .1)]))
        ultra = U((0.0, "Il faut prévenir notre chef"))
        self.assertIn("vite", self.run_vote(turbo, ultra, fallback="t", vad=[[0.0, 3.0]])[0][0]["text"])
        segs, st = self.run_vote(turbo, ultra, fallback="t", vad=[[0.0, 3.0]], probs=self.PR)
        self.assertNotIn("vite", segs[0]["text"])
        self.assertEqual(st["why"].get("t_only_prob-low"), 1)


class LadderNamesTest(unittest.TestCase):
    def test_multi_word_lexicon_names_reach_the_vote(self):
        from types import SimpleNamespace
        import ladder as LD
        e = SimpleNamespace(fl=dict(LD.QUALITY_DEFAULTS, episode_lexicon=True),
                            base_lex={"characters": {"Zorbak coquet": {}, "Marcelin": {}}},
                            lex={"names": [{"name": "Valdoria", "source": "episode"},
                                           {"name": "Fleur", "source": "title_common"}]})
        self.assertEqual(LD._lexicon_names(e), ["Zorbak coquet", "Marcelin", "Valdoria"])
        self.assertEqual(LD._lexicon_names(SimpleNamespace(fl=dict(LD.QUALITY_DEFAULTS, episode_lexicon=False))), [])


if __name__ == "__main__":
    unittest.main()
