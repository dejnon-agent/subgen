"""Model registry: status from a fake cache, progress aggregation, download error paths (no network)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import models as M  # noqa: E402

TURBO = M.BY_ID["whisper-large-v3-turbo"]


def fake_hub(weights_bytes):
    """A hub dir holding the turbo snapshot with a weights file of the given size (sparse)."""
    hub = Path(tempfile.mkdtemp(prefix="hub_"))
    snap = hub / ("models--" + TURBO["repo"].replace("/", "--")) / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    if weights_bytes is not None:
        with open(snap / "weights.safetensors", "wb") as f:
            f.truncate(weights_bytes)
    return hub


class StatusTest(unittest.TestCase):
    def test_missing_complete_and_partial(self):
        self.assertFalse(M.entry(TURBO, fake_hub(None))["present"])  # config only
        self.assertFalse(M.entry(TURBO, fake_hub(TURBO["bytes"] // 2))["present"])  # partial download
        row = M.entry(TURBO, fake_hub(TURBO["bytes"]))
        self.assertTrue(row["present"])
        self.assertEqual(row["have"], TURBO["bytes"])

    def test_dangling_blob_link_is_missing(self):
        hub = fake_hub(None)
        snap = next((hub / ("models--" + TURBO["repo"].replace("/", "--")) / "snapshots").iterdir())
        os.symlink("/nonexistent/blob", snap / "weights.safetensors")
        self.assertFalse(M.entry(TURBO, hub)["present"])

    def test_status_lists_every_model_and_gates_on_required(self):
        st = M.status(fake_hub(None))
        self.assertEqual([m["id"] for m in st["models"]], [m["id"] for m in M.MODELS])
        self.assertFalse(st["ready"])
        self.assertIn("whisper-large-v3-turbo", st["missing"])
        self.assertTrue(all(isinstance(m["bytes"], int) for m in st["models"]))

    def test_registry_covers_the_pipeline_models_with_licences(self):
        ids = {m["id"] for m in M.MODELS}
        self.assertEqual(ids, {"whisper-large-v3-turbo", "whisper-large-v3", "parakeet-ultra", "silero-vad"})
        self.assertEqual(M.BY_ID["parakeet-ultra"]["license"], "CC-BY-4.0")


class DownloadTest(unittest.TestCase):
    def test_unknown_and_package_models_error_cleanly(self):
        events = []
        self.assertFalse(M.download("nope", events.append))
        self.assertEqual(events[-1]["type"], "error")
        self.assertFalse(M.download("silero-vad", events.append))
        self.assertIn("pip", events[-1]["error"])

    def test_network_failure_becomes_an_error_event(self):
        events = []

        def boom(repo, **kw):
            raise OSError("offline")
        self.assertFalse(M.download("parakeet-ultra", events.append, snapshot_download=boom))
        self.assertEqual([e["type"] for e in events], ["start", "error"])
        self.assertIn("offline", events[-1]["error"])

    def test_incomplete_result_is_an_error_not_done(self):
        events = []
        self.assertFalse(M.download("parakeet-ultra", events.append, snapshot_download=lambda repo, **kw: "/x", hub=fake_hub(None)))
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("incomplete", events[-1]["error"])

    def test_progress_aggregates_byte_bars_and_ignores_item_bars(self):
        events = []
        p = M.Progress(events.append, "m", expected=100, min_interval=0)

        class Bar:
            def __init__(self, unit, n, total):
                self.unit, self.n, self.total = unit, n, total
        files, a, b = Bar("it", 1, 2), Bar("B", 30, 60), Bar("B", 10, 60)
        for bar in (files, a, b):
            p.update(bar)
        self.assertEqual(events[-1], {"type": "progress", "id": "m", "done": 40, "total": 120})
        a.n = 60
        p.update(a)
        self.assertEqual(events[-1]["done"], 70)


if __name__ == "__main__":
    unittest.main()
