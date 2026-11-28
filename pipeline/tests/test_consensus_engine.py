"""Self-test for the consensus post-vote path (no GPU).
Run: mlx-venv/bin/python -m unittest experiments/test_consensus_engine.py
(or: cd experiments && python3 -m unittest test_consensus_engine)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import consensus_engine as CE  # noqa: E402
import run_ab_engine as R  # noqa: E402

LONG = ("Tiens, te Zorbak pas, je vais t'aider. Attendez, je suis innocent, ce n'est pas moi qui ai "
        "Zorbaké cette crème glacée. Approchez, approchez, mes chers amis Zorbaks, venez au café "
        "du Zorbak bricoleur apprécier ma nouvelle recette, vite vite, on essaye alors qu'est-ce que "
        "vous en pensez, c'est délicieux n'est-ce pas, je voulais une crème glacée maintenant je suis "
        "content, de toute façon ou d'une autre il faut que je trouve une solution.")


def words(t):
    return CE.count_words(t)


class LongSpan(unittest.TestCase):
    def test_split_cue_keeps_every_word_and_bounds_pieces(self):
        cue = {"start": 351.7, "end": 382.9, "text": LONG}
        parts = CE.split_cue(cue)
        self.assertGreater(len(parts), 3)
        self.assertEqual(sum(words(p["text"]) for p in parts), words(LONG))
        self.assertTrue(all(len(p["text"]) <= CE.SPLIT_MAX_CHARS for p in parts))
        self.assertTrue(all(p["end"] - p["start"] <= CE.SPLIT_MAX_DUR + 0.01 for p in parts))
        self.assertAlmostEqual(parts[0]["start"], 351.7)
        self.assertAlmostEqual(parts[-1]["end"], 382.9)

    def test_old_path_loses_words_new_path_does_not(self):
        cue = {"start": 0.0, "end": 31.0, "text": LONG}
        old = R.clean_cues([dict(cue)], {})
        self.assertLess(sum(words(c["text"]) for c in old), words(LONG) // 2)  # the bug
        st = {}
        new = R.clean_cues(CE.split_cues([dict(cue)]), st, preserve_words=True)
        self.assertEqual(sum(words(c["text"]) for c in new), words(LONG))
        self.assertEqual(st["words_junk"], 0)

    def test_cps_overflow_is_carried_not_deleted(self):
        text = "un deux trois quatre cinq six sept huit neuf dix onze douze treize"
        cues = [{"start": 0.0, "end": 1.0, "text": text}, {"start": 1.05, "end": 3.0, "text": "suite normale ici"}]
        n = sum(words(c["text"]) for c in cues)
        st = {}
        out = R.clean_cues([dict(c) for c in cues], st, preserve_words=True)
        self.assertEqual(sum(words(c["text"]) for c in out), n)
        self.assertGreaterEqual(st["cps_carry"], 1)
        # default behaviour is untouched: the old path still trims
        old_n = sum(words(c["text"]) for c in R.clean_cues([dict(c) for c in cues], {}))
        self.assertLess(old_n, n)


class Credits(unittest.TestCase):
    def test_credit_candidate_rejected_edge_stripped(self):
        self.assertEqual(CE.sanitize_candidate("Sous-titrage ST' 501"), "")
        self.assertEqual(CE.sanitize_candidate("Sous-titres par Jérémy Diaz qui ont beaucoup plus d'allure."),
                         "qui ont beaucoup plus d'allure.")
        self.assertEqual(CE.sanitize_candidate("Bonne soirée. Merci d'avoir regardé cette vidéo."), "Bonne soirée")
        self.assertEqual(CE.sanitize_candidate("Ж 집에 мои 沒有"), "")
        self.assertEqual(CE.sanitize_candidate("Il a dit sous-titrage. Puis il est parti dans la forêt avec ses amis."), "")

    def test_vote_never_picks_credit_and_span_not_emptied(self):
        span = {"start": 117.4, "end": 199.2, "turbo": "Je trouve coquet, qu'est-ce que je vais faire.",
                "ultra": "Je trouve coquet qu'est-ce que je vais faire", "lv3p": "Sous-titrage ST' 501",
                "turbop": "Je trouve coquet, qu'est-ce que je vais faire ?"}
        pick, scores = CE.vote(span)
        self.assertNotEqual(pick, "lv3p")
        self.assertNotIn("lv3p", scores)
        span["pick"] = pick
        cues = CE.merge([{"start": 117.4, "end": 199.2, "text": span["turbo"]}], [span], 700.0)
        self.assertEqual(len(cues), 1)
        self.assertTrue(cues[0]["text"])

    def test_pick_with_edge_credit_keeps_the_dialogue(self):
        span = {"start": 1.0, "end": 9.0, "pick": "lv3p", "turbo": "x", "lv3p": "Sous-titres par Jérémy Diaz qui ont beaucoup plus d'allure, certains d'entre nous."}
        cues = CE.merge([{"start": 1.0, "end": 9.0, "text": "x"}], [span], 700.0)
        self.assertTrue(cues[0]["text"].startswith("qui ont beaucoup"))


class WordCheck(unittest.TestCase):
    def test_junk_words_are_accounted_not_counted_as_loss(self):
        cues = [{"start": 0.0, "end": 3.0, "text": "Bonjour tout le monde"},
                {"start": 4.0, "end": 6.0, "text": "Sous-titrage Société Radio-Canada"},
                {"start": 7.0, "end": 9.0, "text": "je je je je je je je"}]
        st = {}
        out = R.clean_cues([dict(c) for c in cues], st, preserve_words=True)
        w_in = sum(words(c["text"]) for c in cues)
        w_out = sum(words(c["text"]) for c in out)
        self.assertEqual(w_in - st["words_junk"] - st["words_dedup"] - st["words_song_trim"], w_out)


if __name__ == "__main__":
    unittest.main()
