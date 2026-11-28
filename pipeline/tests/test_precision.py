"""Tests for precision.py (A two witnesses, B no merging, C start snapping,
D episode lexicon) and their wiring in consensus_engine / run_ab_engine.
Run: cd experiments && <mlx-venv>/bin/python -m unittest test_precision"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import consensus_engine as CE  # noqa: E402
import precision as P  # noqa: E402
import run_ab_engine as R  # noqa: E402


def W(*items):
    """W((0.0, 'Bonjour'), (0.4, 'toi')) -> parakeet words 0.3 s long."""
    return [[s, s + 0.3, w] for s, w in items]


class TwoWitnessTest(unittest.TestCase):
    turbo = [{"start": 0.0, "end": 3.0, "text": "Merci à tous et à bientôt."},       # music, nobody else
             {"start": 4.0, "end": 6.0, "text": "Bonjour Grand Zorbak."},        # both engines
             {"start": 7.0, "end": 9.0, "text": "Attention là-haut !"}]             # VAD speech, one witness
    words = W((4.1, "Bonjour"), (4.5, "Grand"), (4.9, "Zorbak."))
    vad = [[4.0, 6.0], [7.0, 9.0]]

    def test_drops_single_witness_without_speech(self):
        kept, dropped = P.presence_gate(self.turbo, self.words, self.vad)
        self.assertEqual([c["start"] for c in kept], [4.0, 7.0])
        self.assertEqual(dropped[0]["text"], "Merci à tous et à bientôt.")

    def test_no_vad_map_drops_nothing(self):
        kept, dropped = P.presence_gate(self.turbo, self.words, None)
        self.assertEqual((len(kept), dropped), (3, []))

    def test_presence_marked_and_tiebreak_needs_agreement(self):
        spans = P.mark_presence([{"start": 7.0, "end": 9.0, "turbo": "Attention là-haut !"},
                                 {"start": 4.0, "end": 6.0, "turbo": "Bonjour Grand Zorbak."}], self.words)
        self.assertEqual([x["presence"] for x in spans], [True, False])
        self.assertTrue(P.tiebreak_agrees({"lv3p": "Attention là-haut", "turbop": "Attention, là-haut !"}, CE.sim))
        self.assertFalse(P.tiebreak_agrees({"lv3p": "Attention là-haut", "turbop": "Merci."}, CE.sim))
        self.assertFalse(P.tiebreak_agrees({"lv3p": "Attention", "turbop": ""}, CE.sim))

    def test_merge_drops_span_picked_none(self):
        turbo = [{"start": 1.0, "end": 2.0, "text": "Un."}, {"start": 3.0, "end": 4.0, "text": "Deux."}]
        span = {"start": 3.0, "end": 4.0, "turbo": "Deux.", "pick": "none"}
        self.assertEqual([c["text"] for c in CE.merge(turbo, [span], 10.0)], ["Un."])


class NoMergeTest(unittest.TestCase):
    def test_split_by_slots_keeps_speakers_apart(self):
        slots = [(10.0, 12.0, "Regardez Grand Zorbak !"), (12.5, 13.5, "Mais non !")]
        out = P.split_by_slots("Regardez, Grand Zorbak ! Mais non !", slots)
        self.assertEqual([(c["start"], c["text"]) for c in out],
                         [(10.0, "Regardez, Grand Zorbak !"), (12.5, "Mais non !")])

    def test_split_by_slots_unaligned_words_follow_left_neighbour(self):
        slots = [(0.0, 1.0, "Oui à vos ordres"), (2.0, 4.0, "il vaut mieux que je parte")]
        out = P.split_by_slots("Oui, à vos ordres, chef. Il vaut mieux que je me zorbake d'ici.", slots)
        self.assertEqual(out[0]["text"], "Oui, à vos ordres, chef.")
        self.assertTrue(out[1]["text"].startswith("Il vaut"))

    def test_merge_keep_slots(self):
        turbo = [{"start": 10.0, "end": 12.0, "text": "Regardez Grand Zorbak !"},
                 {"start": 12.5, "end": 13.5, "text": "Mais non !"}]
        span = {"start": 10.0, "end": 13.5, "turbo": "x", "pick": "lv3p",
                "lv3p": "Regardez Grand Zorbak ! Mais non !"}
        self.assertEqual(len(CE.merge(turbo, [span], 60.0)), 1)
        self.assertEqual([c["text"] for c in CE.merge(turbo, [span], 60.0, keep_slots=True)],
                         ["Regardez Grand Zorbak !", "Mais non !"])

    def test_clean_cues_no_merge_keeps_repeated_shouts_and_no_carry(self):
        cues = [{"start": 1.0, "end": 2.0, "text": "Youpi !"}, {"start": 2.5, "end": 3.5, "text": "Youpi !"}]
        st = {}
        self.assertEqual(len(R.clean_cues([dict(c) for c in cues], st, True)), 1)
        self.assertEqual(len(R.clean_cues([dict(c) for c in cues], st, True, no_merge=True)), 2)
        fast = [{"start": 0.0, "end": 1.0, "text": "Mais qu'est-ce que tu racontes là mon pauvre ami, voyons donc !"},
                {"start": 1.1, "end": 3.0, "text": "Rien."}]
        out = R.clean_cues([dict(c) for c in fast], st, True, no_merge=True)
        self.assertEqual(out[-1]["text"], "Rien.")


class SnapTest(unittest.TestCase):
    def test_snaps_early_start_to_onset_minus_lead(self):
        cues = [{"start": 10.0, "end": 14.0, "text": "Creuse, creuse !"}]
        out, st = P.snap_starts(cues, W((11.5, "Creuse,"), (12.0, "creuse")))
        self.assertAlmostEqual(out[0]["start"], 11.4)
        self.assertEqual(st["snapped"], 1)

    def test_never_overlaps_previous_and_keeps_order(self):
        cues = [{"start": 0.0, "end": 5.0, "text": "Avant tout."},
                {"start": 6.0, "end": 7.0, "text": "Bonjour toi"},
                {"start": 7.1, "end": 9.0, "text": "Suite et fin."}]
        out, _ = P.snap_starts(cues, W((4.0, "Bonjour"), (4.3, "toi")))  # onset inside the previous cue
        for a, b in zip(out, out[1:]):
            self.assertLessEqual(a["end"], b["start"])
            self.assertLess(a["start"], b["start"])

    def test_turbo_drift_after_music_moves_cue_later(self):
        # turbo put the line at 0.5 s; parakeet hears it at 10.6 s
        cues = [{"start": 0.5, "end": 5.4, "text": "Je suis dans un jour"},
                {"start": 28.0, "end": 31.0, "text": "Le grand chrome"}]
        words = W((10.6, "Je"), (11.0, "suis"), (11.2, "dans"), (11.4, "un"), (11.7, "jour"))
        out, st = P.snap_starts(cues, words)
        self.assertAlmostEqual(out[0]["start"], 10.5)
        self.assertGreaterEqual(out[0]["end"], 12.0 + 0.2)
        self.assertEqual(out[1]["start"], 28.0)
        self.assertEqual(st["snapped"], 1)

    def test_moved_cue_never_grows_past_max_duration(self):
        cues = [{"start": 0.0, "end": 3.0, "text": "Un deux trois quatre cinq"}]
        words = W((5.0, "Un"), (5.3, "deux"), (5.6, "trois"), (5.9, "quatre"), (20.0, "cinq"))
        out, _ = P.snap_starts(cues, words)
        self.assertLessEqual(out[0]["end"] - out[0]["start"], P.SNAP_MAX_DUR)

    def test_far_shift_needs_a_long_run(self):
        cues = [{"start": 10.0, "end": 11.0, "text": "Oh non !"}]
        out, _ = P.snap_starts(cues, W((20.0, "Oh"), (20.3, "non")))  # +10 s on a 2-word run: no
        self.assertEqual(out[0]["start"], 10.0)

    def test_single_matching_word_is_not_enough(self):
        cues = [{"start": 10.0, "end": 14.0, "text": "Pas maintenant."}]
        out, _ = P.snap_starts(cues, W((12.0, "pas"), (12.4, "encore")))
        self.assertEqual(out[0]["start"], 10.0)

    def test_unaligned_word_leaves_start(self):
        cues = [{"start": 10.0, "end": 14.0, "text": "Oh non !"}]
        out, st = P.snap_starts(cues, W((11.0, "Pourquoi")))
        self.assertEqual((out[0]["start"], st["unaligned"]), (10.0, 1))

    def test_short_first_word_matches_second(self):
        cues = [{"start": 10.0, "end": 14.0, "text": "Oh non, pas encore !"}]
        out, _ = P.snap_starts(cues, W((12.0, "non,"), (12.4, "pas")))
        self.assertAlmostEqual(out[0]["start"], 11.6)


class LexiconTest(unittest.TestCase):
    lex = {"characters": {"Valdoria": {}, "Chloridrice": {}, "Marcelin": {}, "Grand Zorbak": {}, "Buddy": {}},
           "must_not_touch": {"trompe": "", "Gargouille": ""}}

    def test_title_words(self):
        self.assertEqual(P.title_words("157.L' Ami Le Plus Zorbak"), ["Ami", "Zorbak"])

    def test_fr_key_sound_alikes(self):
        self.assertEqual(P.fr_key("Marselin"), P.fr_key("Marcelline"))
        for miss, name in (("Zorbac", "Zorbak"), ("Zorbacque", "Zorbak"), ("Zorbaks", "Zorbak")):
            self.assertEqual(P.fr_key(miss), P.fr_key(name), miss)
        self.assertNotEqual(P.fr_key("Strompe"), P.fr_key("Zorbak"))

    def test_shared_misspellings_are_not_names_but_get_fixed(self):
        turbo = "Il dit que Marselin arrive. Le chat Balthasar miaule."
        ultra = turbo
        self.assertEqual(P.discovered_names(turbo, ultra, {"marcelin", "balthazar"}), [])
        table = P.soundalike_table(["Marcelin", "Balthazar"])
        self.assertEqual(P.fix_soundalikes(turbo, table)[0], "Il dit que Marcelin arrive. Le chat Balthazar miaule.")

    def test_soundalike_keeps_plural_and_skips_ambiguous_short(self):
        table = P.soundalike_table(["Zorbak", "Zorbakette"])
        self.assertEqual(P.fix_soundalikes("Les Zorbacs et Zorbakette.", table)[0],
                         "Les Zorbaks et Zorbakette.")
        self.assertEqual(P.fix_soundalikes("Zorb !", table)[0], "Zorb !")
        self.assertEqual(P.fix_soundalikes("Zorbakocket et Zorbake.", table)[0],
                         "Zorbakocket et Zorbake.")

    def test_soundalike_fix_is_guarded(self):
        table = P.soundalike_table(["Valdoria", "Chloridrice", "Marcelin"], {"gargouille"})
        text, fixes = P.fix_soundalikes("Oh, Chloridris ! Gargouille et Bonjour.", table, protected={"gargouille"})
        self.assertEqual(text, "Oh, Chloridrice ! Gargouille et Bonjour.")
        self.assertEqual(fixes, [("Chloridris", "Chloridrice")])
        self.assertIsNone(P.soundalike("Laconie", table, common={"laconie"}))  # seen lowercase: a word

    def test_episode_lexicon_sources_and_prompt(self):
        turbo = "Bonjour Buddy, dit Rufus. Où est Rufus ?"
        ultra = "Bonjour Buddy, dit Rufus. Ami de Rufus."
        lx = P.episode_lexicon("157.L' Ami Le Plus Zorbak", turbo, ultra, self.lex)
        src = {x["name"]: x["source"] for x in lx["names"]}
        self.assertEqual(src.get("Rufus"), "engines")
        self.assertEqual(src.get("Ami"), "title")
        prompt = P.names_prompt("Marcelin, Valdoria.", lx)
        self.assertIn("Rufus", prompt)
        self.assertNotIn("Buddy", prompt)
        self.assertLessEqual(len(prompt), 230)
        self.assertEqual(prompt.count("Marcelin"), 1)  # already in the base prompt


class ShowLexiconTest(unittest.TestCase):
    """Per-show name lists layered on a global list (synthetic names)."""
    lex = {"_meta": {"version": "t1"}, "characters": {"Zorbak": {}},
           "shows": {"demo": {"match": "Demo Show", "version": "3", "names_prompt": "Dorlan, Valdoria.",
                              "characters": ["Valdemarion", "Dorlan"], "titles": ["général"],
                              "title_words": False,
                              "auto_fix_rules": [{"pattern": r"\bdes Ros\b", "replace": "des Rois"}]}}}

    def demo(self):
        sl = P.show_lexicon(self.lex, "/media/Demo Show/clip.mkv")
        table = P.soundalike_table(["Zorbak"] + list(sl["characters"]))
        rules = P.show_rules(sl)

        def fix(t):
            t = CE.fix_names(t, rules)[0]
            return P.fix_soundalikes(t, table, (), (), sl["show"]["titles"])[0]
        return sl, fix

    def test_global_format_unchanged_without_a_show(self):
        self.assertIs(P.show_lexicon(self.lex, "/x/Other/clip.mkv"), self.lex)

    def test_show_matches_path_and_layers_names(self):
        sl, _ = self.demo()
        self.assertEqual(sl["show"]["name"], "demo")
        self.assertIn("Valdemarion", sl["characters"])
        self.assertIn("Zorbak", sl["characters"])  # inherit_global
        self.assertEqual(P.lexicon_tag("v1", sl), "v1+demo@3")

    def test_show_prompt_is_short(self):
        sl, _ = self.demo()
        lx = P.episode_lexicon("Demo clip", "Le clip", "", sl)
        prompt = P.names_prompt(sl["show"]["names_prompt"], lx)
        self.assertLessEqual(len(prompt), 160)

    def test_names_heard_as_two_words_and_after_titles(self):
        _, fix = self.demo()
        self.assertEqual(fix("Il parle de Val Demarion, notre chef."), "Il parle de Valdemarion, notre chef.")
        self.assertEqual(fix("Général Borlan, ils ont arrêté."), "Général Dorlan, ils ont arrêté.")

    def test_pieces_of_a_long_name_are_not_discovered(self):
        sl, _ = self.demo()
        lx = P.episode_lexicon("Demo clip", "Prévenir Val Demarion, notre chef. Par Jupiter !",
                               "Prévenir Val Demarion, notre chef. Par Jupiter !", sl)
        self.assertEqual(lx["prompt_names"], ["Jupiter"])

    def test_rules_apply_and_common_text_is_kept(self):
        _, fix = self.demo()
        self.assertEqual(fix("Non, des Ros."), "Non, des Rois.")
        for keep in ("Bonjour Pierre Martin.", "Le Ros est là."):
            self.assertEqual(fix(keep), keep)

    def test_titles_do_not_loosen_matching_without_a_show(self):
        table = P.soundalike_table(["Dorli"])
        self.assertEqual(P.fix_soundalikes("Général Borli.", table, titles=["général"])[0], "Général Dorli.")
        self.assertEqual(P.fix_soundalikes("Général Borli.", table)[0], "Général Borli.")  # no titles given


class LadderQualityTest(unittest.TestCase):
    """Flags wired through run_ladder (fake engines from test_ladder)."""

    def setUp(self):
        import tempfile
        import test_ladder as TL
        self.TL = TL
        self.tmp = Path(tempfile.mkdtemp(prefix="quality_test_"))
        self.out = self.tmp / "out"
        self.out.mkdir()

    def ladder(self, fake, flags=None):
        import ladder as LD
        src = self.tmp / "ep.mkv"
        if not src.exists():
            src.write_bytes(b"x" * 100)
        ep = LD.Ep("ep", src, self.out)
        LD.run_ladder([ep], [1, 2, 3], R, fake, log=lambda *_: None,
                      rules_loader=lambda: ([], "lex-1"), flags=flags, lexicon_loader=lambda: {}, vote="span")
        import json
        m = json.loads((self.out / "ep.ab-engine.passes.json").read_text())
        return m, R.parse_srt(self.out / "ep.ab-engine.fr.srt")

    def fake(self, agree=True, vad_gap=None, ultra_silent=False):
        TL = self.TL

        class F(TL.Fake):
            def ultra(s, jobs):  # ultra_silent: parakeet heard nothing over the disputed cues
                res = super().ultra(jobs)
                if ultra_silent:
                    for r in res.values():
                        r["data"] = {"segments": [u for i, u in enumerate(r["data"]["segments"])
                                                  if i not in s.disputed]}
                return res

            def tiebreak(s, key, repo, jobs):
                s.calls.append((key, [j["id"] for j in jobs], sum(len(j["spans"]) for j in jobs)))
                text = ("Bonjour tout le monde, la phrase vue." if agree
                        else {"lv3p": "Une autre chose.", "turbop": "Rien à voir."}[key])
                return {j["id"]: {"ok": True, "secs": 1.0, "data": {CE.span_key(x): text for x in j["spans"]}}
                        for j in jobs}

            def vad(s, jobs):
                s.calls.append(("vad", [j["id"] for j in jobs]))
                speech = [[0.0, vad_gap[0]], [vad_gap[1], TL.DUR]] if vad_gap else [[0.0, TL.DUR]]
                return {j["id"]: {"ok": True, "secs": 0.1, "data": {"speech": speech}} for j in jobs}
        return F(self.tmp)

    def test_hallucination_without_speech_is_dropped_and_recorded(self):
        # turbo cue 10 (52-56 s) has no parakeet witness and no VAD speech
        m, cues = self.ladder(self.fake(vad_gap=(51.5, 56.5)))
        p3 = m["passes"][2]
        self.assertTrue(p3["accepted"], p3["reason"])
        self.assertEqual(p3["hallucination_drops"]["n"], 1)
        self.assertFalse(any(52.0 <= c["start"] < 56.0 for c in cues))
        self.assertTrue(p3["quality_flags"]["two_witness"])

    def test_presence_span_needs_two_agreeing_tiebreakers(self):
        _, kept = self.ladder(self.fake(agree=True, ultra_silent=True))
        self.assertTrue(any(52.0 <= c["start"] < 66.0 for c in kept))
        self.setUp()
        m, kept = self.ladder(self.fake(agree=False))  # parakeet heard other words: a content dispute, voted
        self.assertEqual(m["passes"][2]["presence_dropped"], 0)
        self.setUp()
        m, dropped = self.ladder(self.fake(agree=False, ultra_silent=True))
        self.assertEqual(m["passes"][2]["presence_dropped"], 1)
        self.assertFalse(any(52.0 <= c["start"] < 66.0 for c in dropped))

    def test_flag_off_restores_old_behaviour(self):
        import ladder as LD
        m, cues = self.ladder(self.fake(agree=False, vad_gap=(51.5, 56.5)), flags=LD.quality_flags(["two_witness"]))
        self.assertNotIn("hallucination_drops", m["passes"][2])
        self.assertTrue(any("Un texte" in c["text"] for c in cues))  # the single-witness span is voted, kept
        with self.assertRaises(ValueError):
            LD.quality_flags(["nope"])

    def test_show_prompt_and_rules_reach_the_ladder(self):
        import json
        import ladder as LD
        lex = {"characters": {"Marcelin": {}},
               "shows": {"demo": {"version": "1", "match": "(?i)alpha", "names_prompt": "Alpha, Motus.",
                                  "characters": ["Motus"], "titles": ["général"],
                                  "auto_fix_rules": [{"pattern": "\\bmonde\\b", "replace": "Monde"}]}}}
        fake, prompts = self.fake(), []
        orig = fake.tiebreak

        def tb(key, repo, jobs):
            prompts.extend(j["prompt"] for j in jobs)
            return orig(key, repo, jobs)
        fake.tiebreak = tb
        src = self.tmp / "Alpha ep.mkv"
        src.write_bytes(b"x" * 100)
        ep = LD.Ep("Alpha ep", src, self.out)
        LD.run_ladder([ep], [1, 2, 3], R, fake, log=lambda *_: None,
                      rules_loader=lambda: ([], "lex-1"), lexicon_loader=lambda: lex, vote="span")
        self.assertTrue(prompts and all(p.startswith("Alpha, Motus") for p in prompts), prompts)
        m = json.loads((self.out / "Alpha ep.ab-engine.passes.json").read_text())
        p3 = [x for x in m["passes"] if x["pass"] == 3][0]
        self.assertEqual(p3["show"]["name"], "demo")
        self.assertIn("Monde", (self.out / "Alpha ep.ab-engine.fr.srt").read_text())


class PrimeTest(unittest.TestCase):
    def test_terms_split_clean_and_dedupe(self):
        text = "- Marcelin, Balthazar\n2. Valdoria; marcelin\n\n  Grand Zorbak.  "
        self.assertEqual(P.prime_terms(text), ["Marcelin", "Balthazar", "Valdoria", "Grand Zorbak"])

    def test_prompt_keeps_leading_terms_within_limit(self):
        terms = ["Alpha"] * 1 + [f"Nom{i:02d}" for i in range(40)]
        out = P.prime_prompt(terms, max_chars=40)
        self.assertLessEqual(len(out), 40)
        self.assertTrue(out.startswith("Alpha, Nom00") and out.endswith("."))
        self.assertIsNone(P.prime_prompt([]))

    def test_generic_lexicon_has_only_the_users_names(self):
        lex = P.generic_lexicon("Valenus, Cassivellaunos", ["job-1"])
        show_lex = P.show_lexicon(lex, Path("/x/media/job-1.wav"))
        self.assertEqual(show_lex["show"]["name"], "_prime")
        self.assertEqual(show_lex["show"]["names_prompt"], "Valenus, Cassivellaunos.")
        self.assertEqual(sorted(show_lex["characters"]), ["Cassivellaunos", "Valenus"])
        self.assertEqual(show_lex["show"]["builtin_names"], [])
        self.assertTrue(P.lexicon_tag("v1", show_lex).startswith("v1+_prime@prime-"))

    def test_empty_terms_still_get_a_neutral_prompt_never_a_builtin_one(self):
        show_lex = P.show_lexicon(P.generic_lexicon("  \n ", ["job-1"]), Path("/x/job-1.wav"))
        self.assertEqual(show_lex["show"]["names_prompt"], P.GENERIC_PROMPT)
        self.assertNotIn("Zorbak", show_lex["show"]["names_prompt"])
        self.assertEqual(show_lex["characters"], {})

    def test_generic_lexicon_matches_only_its_own_inputs(self):
        lex = P.generic_lexicon("Valenus", ["job-1"])
        self.assertEqual(P.show_for(lex, "/x/job-1.wav")[0], "_prime")
        self.assertEqual(P.show_for(lex, "/x/other.wav"), (None, {}))

    def test_prime_version_changes_with_terms(self):
        a = P.generic_lexicon("Valenus", ["j"])["shows"]["_prime"]["version"]
        b = P.generic_lexicon("Valenus, Plus", ["j"])["shows"]["_prime"]["version"]
        self.assertNotEqual(a, b)

    def test_generic_lexicon_has_no_builtin_names(self):
        import types
        show_lex = P.show_lexicon(P.generic_lexicon("Valenus", ["job-1"]), Path("/x/job-1.wav"))
        e = types.SimpleNamespace(fl={"episode_lexicon": True}, base_lex=show_lex,
                                  lex={"names": [{"name": "Valenus", "source": "episode"}]})
        self.assertEqual(R.LD._lexicon_names(e), ["Valenus", "Valenus"])

    def test_runner_generic_mode_switches_lexicon_and_rules_off(self):
        kwargs = R.generic_loaders("", ["j"])  # no priming = still generic: never a built-in lexicon
        self.assertEqual(R.generic_loaders(None, ["j"]).keys(), kwargs.keys())
        self.assertEqual(kwargs["rules_loader"](), ([], "generic"))
        self.assertIn("_prime", kwargs["lexicon_loader"]()["shows"])


if __name__ == "__main__":
    unittest.main()
