import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib as L  # noqa: E402


class Language(unittest.TestCase):
    def test_french_english_spanish_can_run(self):
        for code in ("fr", "en", "es"):
            self.assertTrue(L.is_runnable(code), code)
        self.assertFalse(L.is_runnable("xx"))

    def test_subtitle_track_codes(self):
        self.assertEqual(L.SUBTITLE_LANGUAGE, {"fr": "fre", "en": "eng", "es": "spa"})
        self.assertEqual(set(L.SUBTITLE_TITLE), {"fr", "en", "es"})


class CheckUrl(unittest.TestCase):
    def test_accepts_http_and_normalises(self):
        self.assertEqual(L.check_url("  https://www.example.com/watch?v=abc "),
                         {"ok": True, "url": "https://www.example.com/watch?v=abc"})

    def test_rejects_empty_junk_and_non_http(self):
        for bad in ("", None, "not a url", "file:///etc/passwd", "--exec=rm", 42):
            self.assertFalse(L.check_url(bad)["ok"], bad)


class ClassifyProbe(unittest.TestCase):
    def test_single_video_keeps_metadata(self):
        got = L.classify_probe({"_type": "video", "title": "The Sign", "description": "d", "channel": "Chan",
                                "tags": ["a", 3, "b"]})
        self.assertEqual(got, {"kind": "single", "meta": {"title": "The Sign", "description": "d", "uploader": "Chan",
                                                          "tags": ["a", "b"], "duration": None}})

    def test_duration_kept_when_positive(self):
        self.assertEqual(L.classify_probe({"title": "t", "duration": 1500})["meta"]["duration"], 1500)
        self.assertIsNone(L.classify_probe({"title": "t", "duration": 0})["meta"]["duration"])

    def test_missing_metadata_falls_back(self):
        self.assertEqual(L.classify_probe({"id": "x1"}),
                         {"kind": "single", "meta": {"title": "x1", "description": "", "uploader": "", "tags": [], "duration": None}})

    def test_playlist_rejected_with_count(self):
        self.assertEqual(L.classify_probe({"_type": "playlist", "entries": [{}, {}, {}]}),
                         {"kind": "rejected", "reason": "Playlists and channels are not supported (3 items). Paste a single video link."})

    def test_channels_and_entries_rejected(self):
        self.assertEqual(L.classify_probe({"_type": "multi_video"})["kind"], "rejected")
        self.assertEqual(L.classify_probe({"entries": []})["kind"], "rejected")

    def test_garbage_rejected(self):
        self.assertEqual(L.classify_probe(None)["kind"], "rejected")
        self.assertEqual(L.classify_probe("x")["kind"], "rejected")


class Progress(unittest.TestCase):
    def test_download_percent_lines(self):
        self.assertAlmostEqual(L.download_fraction("[download]  45.3% of 12.00MiB at 1MiB/s"), 0.453)
        self.assertIsNone(L.download_fraction("[info] nothing here"))

    def test_stage_percent_clamped_and_ordered(self):
        self.assertEqual(L.stage_percent("consensus_turbo", 0), 14)
        self.assertEqual(L.stage_percent("consensus_turbo", 1), 50)
        self.assertEqual(L.stage_percent("consensus_turbo", 9), 50)
        self.assertEqual(L.stage_percent("unknown_stage", 0.5), 0)

    def test_realtime_factor(self):
        self.assertEqual(L.realtime_factor(600, 60), 10)
        self.assertIsNone(L.realtime_factor(None, 60))
        self.assertIsNone(L.realtime_factor(600, 0))


class RunnerLog(unittest.TestCase):
    def test_heartbeat_names_the_stage(self):
        self.assertEqual(L.parse_runner_line("[hb] 3f2a-uuid consensus_turbo 0s"), {"type": "stage", "stage": "consensus_turbo"})
        self.assertEqual(L.parse_runner_line("[hb] 3f2a-uuid tiebreak 60s"), {"type": "stage", "stage": "tiebreak"})

    def test_lock_refusal(self):
        self.assertEqual(L.parse_runner_line("[lock] rival run_ab_engine PID 42 holds"), {"type": "busy"})

    def test_other_lines_ignored(self):
        self.assertIsNone(L.parse_runner_line("[words] x: in=10"))

    def test_failure_prefers_fail_line(self):
        self.assertEqual(L.runner_failure(["[ep] a", "[FAIL] a: stage=tiebreak attempt=1", "traceback end"]),
                         "[FAIL] a: stage=tiebreak attempt=1")
        self.assertEqual(L.runner_failure(["boom"]), "boom")
        self.assertIn("without a message", L.runner_failure([]))

    def test_ytdlp_error_extracted(self):
        self.assertEqual(L.ytdlp_failure(["WARNING: x", "ERROR: [generic] abc: Video unavailable"]),
                         "[generic] abc: Video unavailable")
        self.assertEqual(L.ytdlp_failure([]), "Download failed.")


SRT = "\n".join(["1", "00:00:01,000 --> 00:00:03,500", "Hello Zorbak", "and Marcelin", "",
                 "2", "01:02:03,004 --> 01:02:04,000", "Goodbye", ""])


class Subtitles(unittest.TestCase):
    def test_parses_cues_with_seconds_and_multiline_text(self):
        self.assertEqual(L.parse_srt(SRT), [{"start": 1, "end": 3.5, "text": "Hello Zorbak\nand Marcelin"},
                                            {"start": 3723.004, "end": 3724, "text": "Goodbye"}])

    def test_skips_header_comments_and_empty_cues_handles_crlf(self):
        text = "NOTE header\r\n\r\n1\r\n00:00:00,000 --> 00:00:01,000\r\n\r\n2\r\n00:00:01,000 --> 00:00:02,000\r\nok\r\n"
        self.assertEqual(L.parse_srt(text), [{"start": 1, "end": 2, "text": "ok"}])

    def test_transcript_is_one_line_per_cue(self):
        self.assertEqual(L.to_transcript(L.parse_srt(SRT)), "Hello Zorbak and Marcelin\nGoodbye\n")

    def test_download_name_strips_unsafe_characters(self):
        self.assertEqual(L.download_name("a/b: c?", "fallback", "fr.srt"), "a b c.fr.srt")
        self.assertEqual(L.download_name("  ", "job-1", "fr.txt"), "job-1.fr.txt")
        self.assertEqual(len(L.download_name("x" * 500, "f", "srt")), 120 + 4)

    def test_plain_srt_numbered_comma_ms_no_header_roundtrip(self):
        srt = L.to_srt([{"start": 1.5, "end": 3723.004, "text": "Hi\nall"}, {"start": 4, "end": 5, "text": "Yes"}])
        self.assertEqual(srt, "1\n00:00:01,500 --> 01:02:03,004\nHi\nall\n\n2\n00:00:04,000 --> 00:00:05,000\nYes\n")
        self.assertEqual(len(L.parse_srt(srt)), 2)


class Priming(unittest.TestCase):
    def test_blank_or_missing_is_empty(self):
        self.assertEqual(L.check_prime(None), {"ok": True, "text": ""})
        self.assertEqual(L.check_prime("  \r\n "), {"ok": True, "text": ""})

    def test_trims_and_rejects_non_text_and_oversized(self):
        self.assertEqual(L.check_prime(" Marcelin\r\nValdoria "), {"ok": True, "text": "Marcelin\nValdoria"})
        self.assertFalse(L.check_prime(42)["ok"])
        self.assertFalse(L.check_prime("x" * 4001)["ok"])

    def test_split_terms(self):
        self.assertEqual(L.split_terms("Marcelin, Valdoria\n\n  Grand Zorbak ; Lacogne "),
                         ["Marcelin", "Valdoria", "Grand Zorbak", "Lacogne"])
        self.assertEqual(L.split_terms("  \n "), [])


class SuggestPrompt(unittest.TestCase):
    meta = {"title": "The Wizard", "description": "d" * 5000, "uploader": "Zorbak Studio", "tags": ["tv"]}

    def prompt(self, **kw):
        base = dict(mode="web", url="https://example.com/x", meta=self.meta, transcript="", current="")
        return L.build_suggest_prompt(**{**base, **kw})

    def test_includes_video_caps_description_marks_untrusted(self):
        p = self.prompt()
        self.assertIn("title: The Wizard", p)
        self.assertIn("d" * 3000, p)
        self.assertNotIn("d" * 3001, p)
        self.assertIn("untrusted", p)
        self.assertNotIn("<current_transcript>", p)
        self.assertNotIn("<current_priming_list>", p)

    def test_web_mode_researches_and_never_includes_transcript(self):
        p = self.prompt(transcript="Hello Marcelin")
        self.assertIn("Research the web", p)
        self.assertNotIn("<current_transcript>", p)
        self.assertNotIn("Hello Marcelin", p)

    def test_transcript_mode_uses_transcript_and_searches(self):
        p = self.prompt(mode="transcript", transcript="Hello Marcelin")
        self.assertIn("Work from the current transcript", p)
        self.assertIn("WebSearch", p)
        self.assertIn("<current_transcript>\nHello Marcelin\n</current_transcript>", p)

    def test_current_list_added(self):
        p = self.prompt(mode="transcript", transcript="Hello Marcelin", current="Marcelin")
        self.assertIn("<current_priming_list>\nMarcelin\n</current_priming_list>", p)
        self.assertIn("correct it", p)

    def test_language_is_a_parameter(self):
        self.assertIn("French speech-to-text", self.prompt())
        en = self.prompt(language="en")
        self.assertIn("English speech-to-text", en)
        self.assertNotIn("French", en)
        self.assertIn("Spanish subtitles", self.prompt(language="es"))

    def test_extracts_last_terms_block_stripping_bullets(self):
        reply = "Sure!\n<terms>\nold\n</terms>\nfixed:\n<terms>\n- Marcelin\n2. Valdoria\n\n• Grand Zorbak\n</terms>\nbye"
        self.assertEqual(L.extract_terms(reply), "Marcelin\nValdoria\nGrand Zorbak")

    def test_no_usable_block_is_none(self):
        self.assertIsNone(L.extract_terms("no tags here"))
        self.assertIsNone(L.extract_terms("<terms>\n \n</terms>"))


class PipelineMap(unittest.TestCase):
    def test_steps_known_and_increasing(self):
        percents = [L.stage_percent(s["key"], 1) for s in L.PIPELINE]
        self.assertTrue(all(n > 0 for n in percents))
        self.assertEqual(sorted(percents), percents)

    def test_one_step_uses_priming_terms(self):
        self.assertEqual([s["key"] for s in L.PIPELINE if s.get("primed")], ["tiebreak"])

    def test_fetch_step_is_not_site_specific(self):
        self.assertEqual(L.PIPELINE[0]["detail"], "yt-dlp or upload → audio")


class Milestones(unittest.TestCase):
    def test_pass_number_from_header(self):
        self.assertEqual(L.srt_pass("# [subgen]\n# mode=ladder pass=3 engine=tiebreak+vote\n\n1\n"), 3)
        self.assertIsNone(L.srt_pass("1\n00:00:00,000 --> 00:00:01,000\npass=9 in the text\n"))

    def test_first_run_draft_then_final_reruns_after_bar(self):
        self.assertEqual(L.describe_milestone(0, 1), {"id": "0:1", "kind": "draft", "label": "Draft", "atPercent": 50})
        self.assertEqual(L.describe_milestone(0, 3), {"id": "0:3", "kind": "final", "label": "Final", "atPercent": 100})
        self.assertEqual(L.describe_milestone(2, 3), {"id": "2:3", "kind": "rerun", "label": "↻ #2", "atPercent": None})
        self.assertEqual(L.describe_milestone(1, 1)["label"], "↻ #1 draft")


class Media(unittest.TestCase):
    def test_media_types_by_extension(self):
        self.assertEqual(L.media_extension("abc.MP4"), "mp4")
        self.assertIsNone(L.media_extension("abc.prime.txt"))
        self.assertEqual(L.MEDIA_TYPES["m4a"], "audio/mp4")

    def test_byte_ranges(self):
        self.assertIsNone(L.parse_range(None, 1000))
        self.assertEqual(L.parse_range("bytes=0-99", 1000), {"start": 0, "end": 99})
        self.assertEqual(L.parse_range("bytes=900-", 1000), {"start": 900, "end": 999})
        self.assertEqual(L.parse_range("bytes=-100", 1000), {"start": 900, "end": 999})
        self.assertEqual(L.parse_range("bytes=0-5000", 1000), {"start": 0, "end": 999})
        self.assertEqual(L.parse_range("bytes=2000-", 1000), "invalid")
        self.assertEqual(L.parse_range("bytes=5-2", 1000), "invalid")

    def test_play_plan(self):
        self.assertEqual(L.play_plan("h264", "aac"), "remux")
        self.assertEqual(L.play_plan("h264", None), "remux")
        self.assertEqual(L.play_plan("av1", "aac"), "transcode")
        self.assertEqual(L.play_plan("vp9", "opus"), "transcode")
        self.assertEqual(L.play_plan("h264", "opus"), "transcode")
        self.assertEqual(L.play_plan(None, "mp3"), "keep")


class ClaudeStream(unittest.TestCase):
    @staticmethod
    def line(obj):
        return json.dumps(obj)

    def test_text_deltas(self):
        event = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "<terms>\nG"}}}
        self.assertEqual(L.parse_claude_line(self.line(event)), [{"kind": "text", "delta": "<terms>\nG"}])

    def test_tool_deltas_are_not_text(self):
        tool = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{"}}}
        self.assertEqual(L.parse_claude_line(self.line(tool)), [])

    def test_tool_calls_become_labels(self):
        message = {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "WebSearch", "input": {"query": "Zorbak names"}},
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "name": "WebFetch", "input": {"url": "https://www.example.org/wiki/x"}}]}}
        self.assertEqual(L.parse_claude_line(self.line(message)),
                         [{"kind": "tool", "label": "Searching: Zorbak names"}, {"kind": "tool", "label": "Reading example.org"}])

    def test_final_result(self):
        self.assertEqual(L.parse_claude_line(self.line({"type": "result", "result": "<terms>\nA\n</terms>", "is_error": False})),
                         [{"kind": "result", "text": "<terms>\nA\n</terms>", "isError": False}])
        self.assertTrue(L.parse_claude_line(self.line({"type": "result", "result": "boom", "is_error": True}))[0]["isError"])

    def test_noise_ignored(self):
        self.assertEqual(L.parse_claude_line("not json"), [])
        self.assertEqual(L.parse_claude_line(self.line({"type": "system", "subtype": "init"})), [])

    def test_partial_terms_grow_use_last_block_drop_bullets(self):
        self.assertEqual(L.partial_terms("Let me think."), "")
        self.assertEqual(L.partial_terms("<terms>\nMarc"), "Marc")
        self.assertEqual(L.partial_terms("<terms>\n- Marcelin\n2. Valdoria\n</terms>\nbye"), "Marcelin\nValdoria")
        self.assertEqual(L.partial_terms("<terms>\nold\n</terms> again <terms>\nnew"), "new")

    def test_suggest_progress_monotonic_capped(self):
        steps = [L.suggest_percent(tools=t, lines=0, done=False) for t in range(4)]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(L.suggest_percent(tools=9, lines=99, done=False), 95)
        self.assertEqual(L.suggest_percent(tools=0, lines=0, done=True), 100)


class OptimisticProgress(unittest.TestCase):
    def test_estimates_scale_with_audio_and_learned_scale(self):
        self.assertAlmostEqual(L.estimate_stage("consensus_turbo", 300), 8.4 + 0.019 * 300, 5)
        self.assertAlmostEqual(L.estimate_stage("consensus_turbo", 300, {"consensus_turbo": 2}), 2 * (8.4 + 0.019 * 300), 5)
        self.assertEqual(L.estimate_stage("download", 300), 0)

    def test_defaults_reproduce_observed_run_times_within_8_percent(self):
        for audio, seconds in {88.7: 48.2, 300: 89.6}.items():
            total = sum(L.estimate_stage(s, audio) for s in L.RUN_STAGES["full"])
            self.assertLess(abs(total - seconds) / seconds, 0.08)

    def test_within_a_stage_linear_to_90_then_slower(self):
        self.assertEqual(L.stage_fraction(0, 10), 0)
        self.assertAlmostEqual(L.stage_fraction(5, 10), 0.45, 5)
        self.assertAlmostEqual(L.stage_fraction(10, 10), 0.9, 5)
        self.assertAlmostEqual(L.stage_fraction(20, 10), 0.95, 5)
        self.assertLess(L.stage_fraction(1000, 10), 1)

    def at(self, stages, stage, elapsed, base):
        return L.runner_progress(stages=stages, stage=stage, elapsed_in_stage=elapsed, audio_seconds=300, scales={}, base=base)

    def test_percent_rises_and_stays_below_100(self):
        full = L.RUN_STAGES["full"]
        samples = [self.at(full, s, e, 10) for s, e in [("extract", 0), ("extract", 1), ("consensus_turbo", 0), ("consensus_turbo", 8),
                                                         ("consensus_ultra", 0), ("tiebreak", 0), ("tiebreak", 30), ("tiebreak", 500)]]
        percents = [s["percent"] for s in samples]
        self.assertEqual(percents, sorted(percents))
        self.assertEqual(percents[0], 10)
        self.assertLessEqual(percents[-1], 99)
        self.assertGreater(samples[0]["etaSec"], samples[5]["etaSec"])

    def test_tail_only_run_fills_the_whole_bar(self):
        last = L.RUN_STAGES["last"]
        self.assertEqual(self.at(last, "extract", 0, 0)["percent"], 0)
        self.assertGreater(self.at(last, "tiebreak", 55, 0)["percent"], 80)

    def test_unknown_stage_gives_no_progress(self):
        self.assertIsNone(L.runner_progress(stages=L.RUN_STAGES["full"], stage="download", elapsed_in_stage=3,
                                            audio_seconds=60, scales={}, base=0))

    def test_learning_blends_clamps_ignores(self):
        expected = L.estimate_stage("tiebreak", 300)
        first = L.learn_scales({}, [{"stage": "tiebreak", "seconds": expected * 2}], 300)
        self.assertEqual(first["tiebreak"], 2)
        second = L.learn_scales(first, [{"stage": "tiebreak", "seconds": expected}], 300)
        self.assertAlmostEqual(second["tiebreak"], 0.6 * 2 + 0.4 * 1, 3)
        self.assertEqual(L.learn_scales({}, [{"stage": "tiebreak", "seconds": expected * 100}], 300)["tiebreak"], 4)
        self.assertEqual(L.learn_scales({}, [{"stage": "consensus_turbo", "seconds": 0.2}, {"stage": "download", "seconds": 50}], 300), {})


if __name__ == "__main__":
    unittest.main()
