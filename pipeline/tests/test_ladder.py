"""Self-tests for the pass ladder with FAKE models (no GPU, no audio).
Run: cd experiments && ../../../Projects/french/mlx-venv/bin/python -m unittest test_ladder
(any python with this repo's experiments/ + scripts/ importable works)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import consensus_engine as CE  # noqa: E402
import ladder as LD  # noqa: E402
import run_ab_engine as R  # noqa: E402

DUR = 400.0


def sentence(i):
    return f"Bonjour tout le monde, voici la phrase numéro {i}, que nous disons ensemble ce matin."


def turbo_segments():
    segs = [{"start": 2.0 + i * 5.0, "end": 6.0 + i * 5.0, "text": " " + sentence(i), "avg_logprob": -0.2,
             "no_speech_prob": 0.0, "compression_ratio": 1.2} for i in range(60)]
    return segs


def ultra_segments(disputed):
    out = []
    for i, s in enumerate(turbo_segments()):
        text = "Un texte complètement différent qui n'a rien à voir ici." if i in disputed else sentence(i)
        out.append({"start": s["start"], "end": s["end"], "text": text, "confidence": 0.9})
    return out


class Fake:
    """Fake models. `calls` records stage order and ids; spans 10..12 are disputed."""

    def __init__(self, tmp, disputed=(10, 11, 12), tb_text=None, fail=()):
        self.tmp, self.disputed, self.fail = Path(tmp), set(disputed), set(fail)
        self.tb_text = tb_text or (lambda span: "Bonjour tout le monde, la phrase vue par les modèles de reprise.")
        self.calls = []

    def extract(self, ep):
        return self.tmp / "x.wav", DUR

    def turbo(self, jobs):
        self.calls.append(("turbo", [j["id"] for j in jobs]))
        return {j["id"]: {"ok": True, "secs": 1.0, "data": {"segments": turbo_segments()}} for j in jobs}

    def ultra(self, jobs):
        self.calls.append(("ultra", [j["id"] for j in jobs]))
        if "ultra" in self.fail:
            return {j["id"]: {"ok": False, "error": "boom"} for j in jobs}
        return {j["id"]: {"ok": True, "secs": 1.0, "data": {"segments": ultra_segments(self.disputed)}} for j in jobs}

    def tiebreak(self, key, repo, jobs):
        self.calls.append((key, [j["id"] for j in jobs], sum(len(j["spans"]) for j in jobs)))
        return {j["id"]: {"ok": True, "secs": 1.0, "data": {LD.span_key(x): self.tb_text(x) for x in j["spans"]}}
                for j in jobs}


class LadderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ladder_test_"))
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.rules_loader = lambda: ([], "lex-1")

    def eps(self, *stems):
        res = []
        for s in stems:
            src = self.tmp / f"{s}.mkv"
            if not src.exists():  # never touch it again: size + mtime are part of the cache key
                src.write_bytes(b"x" * 1000)
            res.append(LD.Ep(s, src, self.out))
        return res

    def run_ladder(self, eps, fake, passes=(1, 2, 3), force=None, rules_loader=None):
        return LD.run_ladder(eps, list(passes), R, fake, force=force, log=lambda *_: None,
                             rules_loader=rules_loader or self.rules_loader, vote="span")

    def manifest(self, stem):
        return json.loads((self.out / f"{stem}.ab-engine.passes.json").read_text())


class Ordering(LadderTest):
    def test_stage_major_one_model_at_a_time(self):
        fake = Fake(self.tmp)
        res = self.run_ladder(self.eps("a", "b"), fake)
        self.assertEqual([c[0] for c in fake.calls], ["turbo", "ultra", "lv3p", "turbop"])  # no alternating
        for c in fake.calls:
            self.assertEqual(c[1], ["a", "b"])  # every episode in the SAME batch
        self.assertEqual({r["status"] for r in res.values()}, {"ok"})


class FullRun(LadderTest):
    def test_manifest_files_and_noop_rerun(self):
        fake = Fake(self.tmp)
        eps = self.eps("a")
        self.run_ladder(eps, fake)
        m = self.manifest("a")
        self.assertEqual([p["pass"] for p in m["passes"]], [1, 2, 3])
        self.assertTrue(all(p["accepted"] for p in m["passes"]))
        self.assertEqual(m["passes"][2]["words"]["lost"], 0)
        self.assertEqual(m["passes"][1]["disputed_spans"], 1)  # three adjacent cues merge into one span
        main = self.out / "a.ab-engine.fr.srt"
        self.assertEqual(LD.sha256_file(main), m["current_sha256"])
        self.assertEqual(LD.sha256_file(self.out / "a.pass3.srt"), m["passes"][2]["sha256"])
        self.assertTrue((self.out / "a.pass1.srt").is_file())  # P1 output kept after P3 replaced it
        self.assertNotEqual((self.out / "a.pass1.srt").read_text(), main.read_text())
        cand = json.loads((self.out / "a.ab-engine.candidates.json").read_text())
        self.assertEqual(cand["pass"], 3)
        self.assertEqual(len(cand["cues"]), len(R.parse_srt(main)))
        self.assertFalse(list(self.out.glob("*.tmp*")))  # atomic writes leave no temp files
        # second run: nothing to do, no model is touched
        fake2 = Fake(self.tmp)
        res = self.run_ladder(self.eps("a"), fake2)
        self.assertEqual(fake2.calls, [])
        self.assertEqual(res["a"]["status"], "noop")

    def test_resume_partial_then_upgrade(self):
        fake = Fake(self.tmp)
        self.run_ladder(self.eps("a"), fake, passes=(1,))
        self.assertEqual(self.manifest("a")["passes"][0]["pass"], 1)
        self.assertFalse((self.out / "a.ab-engine.candidates.json").exists())
        p1 = (self.out / "a.ab-engine.fr.srt").read_text()
        fake2 = Fake(self.tmp)
        self.run_ladder(self.eps("a"), fake2, passes=(1, 2, 3))
        self.assertNotIn("turbo", [c[0] for c in fake2.calls])  # turbo came from the cache
        self.assertEqual(fake2.calls[0][0], "ultra")
        self.assertNotEqual((self.out / "a.ab-engine.fr.srt").read_text(), p1)

    def test_crash_midway_keeps_p1_and_resumes(self):
        eps = self.eps("a")
        res = self.run_ladder(eps, Fake(self.tmp, fail=("ultra",)))
        self.assertEqual(res["a"]["status"], "failed")
        self.assertTrue(res["a"]["keep_output"])  # the P1 SRT survives: never quarantined for a later pass
        m = self.manifest("a")
        self.assertEqual([p["pass"] for p in m["passes"]], [1])  # no half-recorded pass
        main = self.out / "a.ab-engine.fr.srt"
        self.assertEqual(LD.sha256_file(main), m["current_sha256"])
        fake = Fake(self.tmp)
        res = self.run_ladder(self.eps("a"), fake)
        self.assertEqual(res["a"]["status"], "ok")
        self.assertNotIn("turbo", [c[0] for c in fake.calls])
        self.assertEqual([p["pass"] for p in self.manifest("a")["passes"]], [1, 2, 3])


class CacheInvalidation(LadderTest):
    def test_audio_change_recomputes_everything(self):
        self.run_ladder(self.eps("a"), Fake(self.tmp))
        eps = self.eps("a")
        (self.tmp / "a.mkv").write_bytes(b"y" * 2000)  # different audio fingerprint
        fake = Fake(self.tmp)
        self.run_ladder(eps, fake, force=3)  # re-run P3 only, but the fingerprint changed
        self.assertEqual([c[0] for c in fake.calls][:2], ["turbo", "ultra"])

    def test_lexicon_change_recomputes_disputes_not_models(self):
        self.run_ladder(self.eps("a"), Fake(self.tmp))
        fake = Fake(self.tmp)
        self.run_ladder(self.eps("a"), fake, force=3, rules_loader=lambda: ([], "lex-2"))
        names = [c[0] for c in fake.calls]
        self.assertNotIn("turbo", names)
        self.assertNotIn("ultra", names)

    def test_force_pass_3_reruns_only_the_tiebreak(self):
        self.run_ladder(self.eps("a"), Fake(self.tmp))
        fake = Fake(self.tmp)
        self.run_ladder(self.eps("a"), fake, force=3)
        self.assertEqual([c[0] for c in fake.calls], ["lv3p", "turbop"])

    def test_tiebreak_cache_is_per_span(self):
        self.run_ladder(self.eps("a"), Fake(self.tmp, disputed=(10,)), passes=(1, 2, 3))
        fake = Fake(self.tmp, disputed=(10, 30))  # a second dispute appears (new ultra text)
        # new ultra output: cache key for ultra is unchanged, so force P2 to recompute it
        self.run_ladder(self.eps("a"), fake, force=2)
        lv = [c for c in fake.calls if c[0] == "lv3p"][0]
        self.assertEqual(lv[2], 2)  # forced P3 recomputes both spans (force ignores caches)
        fake = Fake(self.tmp, disputed=(10, 30))
        self.run_ladder(self.eps("a"), fake, force=3)
        self.assertEqual([c[0] for c in fake.calls], ["lv3p", "turbop"])


class UpgradeGate(LadderTest):
    def test_bad_p3_is_rejected_and_p1_kept(self):
        # most of the episode is disputed and both tiebreakers answer one word: P3 would gut the SRT
        fake = Fake(self.tmp, disputed=range(0, 58), tb_text=lambda span: "oui")
        eps = self.eps("a")
        res = self.run_ladder(eps, fake)
        m = self.manifest("a")
        p3 = m["passes"][2]
        self.assertFalse(p3["accepted"])
        self.assertIn("word_regression", p3["reason"])
        p1 = self.out / "a.pass1.srt"
        main = self.out / "a.ab-engine.fr.srt"
        self.assertEqual(main.read_bytes(), p1.read_bytes())  # the P1 file is still the SRT
        self.assertEqual(LD.sha256_file(main), m["current_sha256"])
        self.assertTrue((self.out / "a.pass3.srt").is_file())  # rejected output kept for inspection
        self.assertFalse((self.out / "a.ab-engine.candidates.json").exists())
        self.assertEqual(res["a"]["status"], "ok")
        self.assertEqual(res["a"]["pass_level"], 2)

    def test_manual_edit_is_never_clobbered(self):
        self.run_ladder(self.eps("a"), Fake(self.tmp), passes=(1,))
        main = self.out / "a.ab-engine.fr.srt"
        main.write_text(main.read_text() + "\n99\n00:09:00,000 --> 00:09:02,000\nCorrigé à la main\n")
        edited = main.read_bytes()
        self.run_ladder(self.eps("a"), Fake(self.tmp), passes=(1, 2, 3))
        self.assertEqual(main.read_bytes(), edited)
        p3 = self.manifest("a")["passes"][-1]
        self.assertFalse(p3["accepted"])
        self.assertIn("manual_edit_detected", p3["reason"])

    def test_gate_unit(self):
        ok_words = {"in": 10, "expected_out": 10, "out": 10, "lost": 0, "lost_pct": 0.0}
        cue = lambda t, a=0.0, b=3.0: {"start": a, "end": b, "text": t}  # noqa: E731
        self.assertTrue(LD.gate([cue("Bonjour tout le monde")], ok_words)[0])
        self.assertFalse(LD.gate([cue("Sous-titrage Radio-Canada")], ok_words)[0])
        self.assertFalse(LD.gate([cue("Ж 집에 мои")], ok_words)[0])
        self.assertFalse(LD.gate([cue("a b", 0, 3), cue("c d", 2, 5)], ok_words)[0])  # overlap
        self.assertFalse(LD.gate([cue("x" * 120, 0, 8)], ok_words)[0])  # too long
        lossy = dict(ok_words, expected_out=100, out=90, lost=10, lost_pct=10.0)
        self.assertIn("word_loss", LD.gate([cue("Bonjour")], lossy)[1])
        self.assertFalse(LD.gate([cue("Bonjour tout")], dict(ok_words, out=5), prev_words=100)[0])
        self.assertTrue(LD.gate([cue("Bonjour tout")], dict(ok_words, out=5), prev_words=None)[0])


class Adoption(LadderTest):
    def adopt(self, mode):
        (self.out / "a.ab-engine.fr.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nancienne version\n")
        (self.out / "a.ab-engine.timings.json").write_text(json.dumps({"status": "ok", "mode": mode}))

    def test_legacy_ab_is_not_downgraded(self):
        self.adopt("ab")
        fake = Fake(self.tmp)
        res = self.run_ladder(self.eps("a"), fake)
        self.assertEqual(fake.calls, [])
        self.assertEqual(res["a"]["status"], "noop")

    def test_legacy_fast_is_level_1_and_upgraded_with_a_backup(self):
        self.adopt("fast")
        fake = Fake(self.tmp)
        self.run_ladder(self.eps("a"), fake)
        self.assertEqual(fake.calls[0][0], "turbo")  # P2/P3 need the ladder's own turbo cache
        self.assertEqual((self.out / "a.pass0.srt").read_text().count("ancienne version"), 1)  # old file kept
        self.assertNotIn("ancienne version", (self.out / "a.ab-engine.fr.srt").read_text())


if __name__ == "__main__":
    unittest.main()


class DecodeKnobs(LadderTest):
    """--decode: wordprob / prompt_all / cond reach the turbo jobs and the cache keys."""

    class Recording(Fake):
        def turbo(self, jobs):
            self.opts = getattr(self, "opts", []) + [j.get("opts") for j in jobs]
            return super().turbo(jobs)

    def run_decode(self, fake, decode, vote="word-turbofb-tb"):
        return LD.run_ladder(self.eps("a"), [1, 2, 3], R, fake, log=lambda *_: None,
                             rules_loader=self.rules_loader, lexicon_loader=lambda: {}, vote=vote,
                             spell=lambda ws: {}, decode=decode)

    def test_default_turbo_key_is_unchanged(self):
        self.assertEqual(LD.key_turbo("fp")["params"], "fr,noCond,noPrompt,unchunked")
        self.assertNotEqual(LD.key_turbo("fp", {"wordprob"}), LD.key_turbo("fp"))
        with self.assertRaises(ValueError):
            LD.decode_knobs(["nope"])

    def test_wordprob_and_cond_reach_the_turbo_job(self):
        fake = self.Recording(self.tmp)
        self.run_decode(fake, {"wordprob", "cond"})
        self.assertEqual(fake.opts, [{"word_probs": False, "cond": True},   # the text
                                     {"word_probs": True, "cond": True}])   # the probability side-car

    def test_prompt_all_runs_a_second_prompted_turbo_after_parakeet(self):
        fake = self.Recording(self.tmp)
        res = self.run_decode(fake, {"prompt_all"})
        self.assertEqual([c[0] for c in fake.calls][:3], ["turbo", "ultra", "turbo"])
        self.assertTrue(fake.opts[1]["carry_prompt"])
        self.assertEqual(fake.opts[1]["prompt"], CE.NAMES_PROMPT)
        self.assertEqual(fake.opts[1]["temperature"], 0.0)          # greedy: deterministic
        self.assertEqual(fake.opts[1]["deadline_s"], LD.prompt_budget_s(DUR))  # watchdog budget
        self.assertNotIn("temperature", fake.opts[0])               # plain turbo keeps its fallback
        self.assertEqual(res["a"]["status"], "ok")
        self.assertEqual(self.manifest("a")["passes"][-1]["decode"], ["prompt_all"])
        fake2 = self.Recording(self.tmp)
        self.run_decode(fake2, {"prompt_all"})
        self.assertNotIn("turbo", [c[0] for c in fake2.calls])  # both turbo passes cached


class GreedyTiebreak(LadderTest):
    class Recording(Fake):
        def tiebreak(self, key, repo, jobs):
            self.tb_temps = getattr(self, "tb_temps", []) + [j.get("temperature") for j in jobs]
            self.tb_seeds = getattr(self, "tb_seeds", []) + [j.get("seed") for j in jobs]
            return super().tiebreak(key, repo, jobs)

    def run_decode(self, fake, decode):
        return LD.run_ladder(self.eps("a"), [1, 2, 3], R, fake, log=lambda *_: None,
                             rules_loader=self.rules_loader, lexicon_loader=lambda: {},
                             vote="word-turbofb-tb", spell=lambda ws: {}, decode=decode)

    def test_greedy_tb_sets_temperature_zero_on_tiebreak_jobs_and_the_cache_key(self):
        fake = self.Recording(self.tmp)
        self.run_decode(fake, {"greedy_tb"})
        self.assertTrue(fake.tb_temps and all(t == 0.0 for t in fake.tb_temps))
        self.assertNotEqual(LD.key_tiebreak("fp", "r", "p", {"temperature": 0.0}), LD.key_tiebreak("fp", "r", "p"))
        self.assertNotIn("temperature", LD.key_tiebreak("fp", "r", "p"))  # old caches stay valid

    def test_seeded_keeps_the_fallback_but_seeds_prompted_turbo_and_tiebreak(self):
        fake = self.Recording(self.tmp)
        fake.opts = []
        orig = fake.turbo
        fake.turbo = lambda jobs: (fake.opts.extend(j["opts"] for j in jobs), orig(jobs))[1]
        self.run_decode(fake, {"prompt_all", "seeded"})
        self.assertEqual(fake.opts[1]["seed"], 0)
        self.assertNotIn("temperature", fake.opts[1])
        self.assertTrue(all(t is None for t in fake.tb_temps) and all(s == 0 for s in fake.tb_seeds))
        self.assertNotEqual(LD.key_turbo("fp", {"prompt_all", "seeded"}, "p"), LD.key_turbo("fp", {"prompt_all"}, "p"))

    def test_default_tiebreak_jobs_keep_the_random_fallback(self):
        fake = self.Recording(self.tmp)
        self.run_decode(fake, set())
        self.assertTrue(all(t is None for t in fake.tb_temps))


class PromptWatchdog(LadderTest):
    class Hanging(Fake):
        def turbo(self, jobs):
            self.calls.append(("turbo", [j["id"] for j in jobs]))
            if any(j["opts"].get("prompt") for j in jobs):
                return {j["id"]: {"ok": False, "error": "DecodeTimeout: over budget"} for j in jobs}
            return {j["id"]: {"ok": True, "secs": 1.0, "data": {"segments": turbo_segments()}} for j in jobs}

    def test_timed_out_prompted_decode_falls_back_to_plain_turbo_and_says_so(self):
        logs = []
        res = LD.run_ladder(self.eps("a"), [1, 2, 3], R, self.Hanging(self.tmp), log=logs.append,
                            rules_loader=self.rules_loader, lexicon_loader=lambda: {},
                            vote="word-turbofb-tb", spell=lambda ws: {}, decode={"prompt_all"})
        self.assertEqual(res["a"]["status"], "ok")
        self.assertTrue(any("FELL BACK to plain turbo" in l for l in logs))
        self.assertIn("DecodeTimeout", self.manifest("a")["passes"][-1]["prompt_fallback"])

    def test_budget_scales_with_audio_and_has_a_floor(self):
        self.assertEqual(LD.prompt_budget_s(660), 363)
        self.assertEqual(LD.prompt_budget_s(60), LD.PROMPT_BUDGET_MIN_S)


class CarriedPrompt(unittest.TestCase):
    def test_deadline_raises_decode_timeout_and_restores_options(self):
        import importlib
        T = importlib.import_module("mlx_whisper.transcribe")
        orig = T.DecodingOptions
        now = [0.0]
        with self.assertRaises(CE.DecodeTimeout):
            with CE.carried_prompt("x", deadline_s=10, clock=lambda: now[0]):
                T.DecodingOptions(prompt=[])      # inside the budget
                now[0] = 11.0
                T.DecodingOptions(prompt=[])      # a temperature retry past it
        self.assertIs(T.DecodingOptions, orig)

    def test_hard_backstop_fires_the_exit_after_deadline_plus_grace(self):
        fired = []
        t = CE._hard_backstop("a", 0.01, grace=0.01, exit_fn=fired.append)
        t.join(1)
        self.assertEqual(fired, [3])
        self.assertIsNone(CE._hard_backstop("a", None))

    def test_seed_sampler_makes_mlx_sampling_reproducible(self):
        import mlx.core as mx
        CE.seed_sampler(0); a = mx.random.categorical(mx.zeros((1, 50))).item()
        CE.seed_sampler(0); b = mx.random.categorical(mx.zeros((1, 50))).item()
        self.assertEqual(a, b)
        CE.seed_sampler(None)  # no-op

    def test_temperature_is_passed_to_whisper_only_when_set(self):
        import mlx_whisper
        seen = []
        orig = mlx_whisper.transcribe
        mlx_whisper.transcribe = lambda wav, **kw: seen.append(kw) or {"segments": []}
        try:
            CE.pass_turbo("w.wav", {"temperature": 0.0})
            CE.pass_turbo("w.wav", {})
        finally:
            mlx_whisper.transcribe = orig
        self.assertEqual(seen[0]["temperature"], 0.0)
        self.assertNotIn("temperature", seen[1])


    def test_empty_window_prompts_get_the_names_and_the_patch_is_undone(self):
        import importlib
        T = importlib.import_module("mlx_whisper.transcribe")
        orig = T.DecodingOptions
        with CE.carried_prompt("Alpha, Omega."):
            self.assertEqual(T.DecodingOptions(prompt=[]).prompt, "Alpha, Omega.")
            self.assertEqual(T.DecodingOptions(prompt=[5, 6]).prompt, [5, 6])  # first window: its own tokens
        self.assertIs(T.DecodingOptions, orig)
        with CE.carried_prompt(None):
            self.assertIs(T.DecodingOptions, orig)


class DefaultConfigIsT20(unittest.TestCase):
    """A bare run is T20: word-turbofb-tb vote, quality flags on, no decode knobs (pure, no models)."""

    def test_default_config(self):
        self.assertEqual(LD.default_config(), {
            "vote": "word-turbofb-tb",
            "quality": {"two_witness": True, "no_merge": True, "snap_starts": True, "episode_lexicon": True},
            "decode": []})

    def test_cli_default_vote_matches(self):
        import inspect
        self.assertEqual(inspect.signature(LD.run_ladder).parameters["vote"].default, LD.DEFAULT_VOTE)
        self.assertEqual(inspect.signature(R.process_ladder).parameters["vote"].default, LD.DEFAULT_VOTE)

    def test_other_modes_and_t23_knobs_stay_selectable(self):
        self.assertIn("span", LD.VOTE_MODES)
        self.assertEqual(LD.decode_knobs(["prompt_all", "seeded"]), frozenset({"prompt_all", "seeded"}))
