import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetcher as F  # noqa: E402

URL = "https://example.com/watch?v=abc"


class Resolve(unittest.TestCase):
    def test_env_override_wins(self):
        self.assertEqual(F.resolve_ytdlp({"YT_DLP": "/opt/tools/yt-dlp"}), ["/opt/tools/yt-dlp"])

    def test_path_then_module_then_none(self):
        with mock.patch("shutil.which", return_value="/usr/local/bin/yt-dlp"):
            self.assertEqual(F.resolve_ytdlp({}), ["/usr/local/bin/yt-dlp"])
        with mock.patch("shutil.which", return_value=None), mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertEqual(F.resolve_ytdlp({}), [sys.executable, "-m", "yt_dlp"])
        with mock.patch("shutil.which", return_value=None), mock.patch("importlib.util.find_spec", return_value=None):
            self.assertIsNone(F.resolve_ytdlp({}))


class JsRuntime(unittest.TestCase):
    def test_uses_node_only_when_deno_is_absent(self):
        have = lambda *names: (lambda name: f"/bin/{name}" if name in names else None)
        self.assertEqual(F.js_runtime_args(have("node")), ["--js-runtimes", "node"])
        self.assertEqual(F.js_runtime_args(have("deno", "node")), [])
        self.assertEqual(F.js_runtime_args(have()), [])


class Argv(unittest.TestCase):
    def test_probe_is_flat_and_site_agnostic(self):
        argv = F.probe_argv(["yt-dlp"], URL)
        self.assertEqual(argv[0], "yt-dlp")
        for flag in ("--flat-playlist", "--skip-download", "-J"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[-1], URL)
        self.assertNotIn("--extractor-args", argv)

    def test_download_one_small_video_to_the_stem(self):
        argv = F.download_argv(["yt-dlp"], URL, "/data/media/job1")
        self.assertIn("--no-playlist", argv)
        self.assertIn("--newline", argv)
        self.assertEqual(argv[argv.index("-o") + 1], "/data/media/job1.%(ext)s")
        self.assertEqual(argv[argv.index("-f") + 1], F.VIDEO_FORMAT)
        self.assertNotIn("--extractor-args", argv)
        self.assertEqual(argv[-1], URL)

    def test_command_prefix_with_module_form(self):
        self.assertEqual(F.probe_argv(["py", "-m", "yt_dlp"], URL)[:3], ["py", "-m", "yt_dlp"])


class Failures(unittest.TestCase):
    def test_missing_binary_is_a_clear_error(self):
        with self.assertRaises(F.FetchError) as ctx:
            F.probe(URL, cmd=["/nonexistent/yt-dlp"])
        self.assertIn("yt-dlp not found", str(ctx.exception))
        with mock.patch.object(F, "resolve_ytdlp", return_value=None):
            with self.assertRaises(F.FetchError):
                F.download(URL, "/tmp/x")

    def test_probe_and_download_with_a_fake_tool(self):
        import os
        import stat
        import tempfile
        d = Path(tempfile.mkdtemp(prefix="fetcher_test_"))
        tool = d / "fake-ytdlp"
        info = json.dumps({"title": "Clip", "duration": 12})
        tool.write_text(f"""#!/bin/sh
case "$*" in
  *-J*) echo '{info}' ;;
  *--newline*) echo "[download]  50.0% of 1MiB"; echo "[download] 100% of 1MiB"; : > "{d}/out.mp4" ;;
esac
""")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
        self.assertEqual(F.probe(URL, cmd=[str(tool)])["meta"]["title"], "Clip")
        seen = []
        F.download(URL, str(d / "out"), seen.append, cmd=[str(tool)])
        self.assertEqual(seen, [0.5, 1.0])
        self.assertTrue((d / "out.mp4").exists())

        bad = d / "bad-ytdlp"
        bad.write_text("#!/bin/sh\necho 'ERROR: [generic] nope: Unsupported URL' >&2\nexit 1\n")
        bad.chmod(bad.stat().st_mode | stat.S_IXUSR)
        with self.assertRaises(F.FetchError) as ctx:
            F.probe(URL, cmd=[str(bad)])
        self.assertEqual(str(ctx.exception), "[generic] nope: Unsupported URL")


if __name__ == "__main__":
    unittest.main()
