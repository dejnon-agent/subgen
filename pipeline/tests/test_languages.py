"""Language profiles and the language-aware text handling (no models, no GPU)."""
import os
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import consensus_engine as CE  # noqa: E402
import languages as L  # noqa: E402
import ladder as LD  # noqa: E402
import precision as P  # noqa: E402
import run_ab_engine as R  # noqa: E402
import subtext as S  # noqa: E402

KEYS = {"code", "name", "native", "whisper", "spell", "prompt", "stop", "halluc", "credit", "key_rules", "silent"}


class Using(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("SUBGEN_LANGUAGE")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("SUBGEN_LANGUAGE", None)
        else:
            os.environ["SUBGEN_LANGUAGE"] = self._old


class Profiles(Using):
    def test_every_profile_is_complete_and_compiles(self):
        self.assertEqual(L.codes(), ["fr", "en", "es"])
        for code, prof in L.PROFILES.items():
            self.assertEqual(set(prof), KEYS, code)
            re.compile(prof["credit"])
            for a, _ in prof["key_rules"]:
                re.compile(a)
            self.assertTrue(prof["prompt"].endswith("."))

    def test_default_is_french_and_unknown_falls_back(self):
        os.environ.pop("SUBGEN_LANGUAGE", None)
        self.assertEqual(L.current()["code"], "fr")
        os.environ["SUBGEN_LANGUAGE"] = "xx"
        self.assertEqual(L.current()["code"], "fr")
        with self.assertRaises(ValueError):
            L.use("xx")
        L.use("en")
        self.assertEqual((os.environ["SUBGEN_LANGUAGE"], L.current()["whisper"]), ("en", "en"))


class TextHandling(Using):
    def test_hallucinations_and_credits_follow_the_language(self):
        L.use("en")
        self.assertTrue(S.is_hallucination("Thanks for watching"))
        self.assertFalse(S.is_hallucination("Merci d'avoir regardé"))
        self.assertTrue(R.is_src_cue("Subtitles by the Amara.org community"))
        self.assertFalse(R.is_src_cue("We turn the subtitles on."))
        L.use("es")
        self.assertTrue(S.is_hallucination("gracias por ver el video"))
        self.assertTrue(R.is_src_cue("Subtítulos realizados por la comunidad"))
        L.use("fr")
        self.assertTrue(S.is_hallucination("Merci d'avoir regardé"))
        self.assertTrue(R.is_src_cue("Sous-titrage ST' 501"))

    def test_clean_cues_drops_credits_in_english(self):
        L.use("en")
        cues = [{"start": 0.0, "end": 2.0, "text": "Subtitles by the Amara.org community"},
                {"start": 3.0, "end": 5.0, "text": "Hello there, my friend."}]
        st = {}
        out = R.clean_cues(cues, st, True)
        self.assertEqual([c["text"] for c in out], ["Hello there, my friend."])

    def test_phonetic_key_sound_alikes_per_language(self):
        L.use("en")
        self.assertEqual(P.phonetic_key("Catherine"), P.phonetic_key("Katherine"))
        self.assertEqual(P.phonetic_key("Phillip"), P.phonetic_key("Filip"))
        self.assertNotEqual(P.phonetic_key("Thomas"), P.phonetic_key("Tamara"))
        table = P.soundalike_table(["Katherine"])
        self.assertEqual(P.fix_soundalikes("Hello Catherine.", table)[0], "Hello Katherine.")
        L.use("es")
        self.assertEqual(P.phonetic_key("Vicente"), P.phonetic_key("Bicente"))
        self.assertEqual(P.phonetic_key("Hernán"), P.phonetic_key("Ernan"))
        L.use("fr")
        self.assertEqual(P.fr_key("Marselin"), P.fr_key("Marcelline"))

    def test_stop_words_follow_the_language(self):
        L.use("en")
        self.assertIn("the", P.stop_words())
        self.assertNotIn("le", P.stop_words())
        L.use("es")
        self.assertIn("pero", P.stop_words())

    def test_prompts_follow_the_language(self):
        L.use("en")
        self.assertEqual(P.generic_prompt(), L.PROFILES["en"]["prompt"])
        self.assertEqual(P.generic_lexicon("", ["j"])["shows"]["_prime"]["names_prompt"], L.PROFILES["en"]["prompt"])
        self.assertEqual(P.generic_lexicon("Marcelin", ["j"])["shows"]["_prime"]["names_prompt"], "Marcelin.")


class Plumbing(Using):
    def test_output_name_and_cache_keys_carry_the_language(self):
        L.use("en")
        self.assertTrue(str(LD.Ep("a", Path("/x/a.mp4"), Path("/tmp/o")).main).endswith("a.ab-engine.en.srt"))
        self.assertEqual(LD.key_turbo("fp")["lang"], "en")
        self.assertEqual(LD.key_tiebreak("fp", "repo")["lang"], "en")
        L.use("fr")
        self.assertNotIn("lang", LD.key_turbo("fp"))  # French keys unchanged: old caches stay valid

    def test_runner_language_flag_and_print_config(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            R.main(["--input", __file__, "--language", "es", "--print-config"])
        self.assertIn('"language": "es"', buf.getvalue())
        self.assertEqual(os.environ["SUBGEN_LANGUAGE"], "es")
        with self.assertRaises(SystemExit):
            R.main(["--input", __file__, "--language", "xx", "--print-config"])

    def test_whisper_language_is_not_hard_coded(self):
        src = (Path(CE.__file__)).read_text(encoding="utf-8")
        self.assertNotIn('language="fr"', src)
        self.assertNotIn('"language": "fr"', src)


if __name__ == "__main__":
    unittest.main()
