#!/usr/bin/env python3
"""Model registry, status and on-demand download (Hugging Face hub, or a bundled pip package).

  python pipeline/models.py status [--json]      per-model present / missing / size; exit 0 when every required one is ready
  python pipeline/models.py download [ID ...]    fetch the given models (default: every missing required one);
                                                 one JSON object per line on stdout: start / progress / done / error

Models land in the standard Hugging Face cache (HF_HOME), the same place mlx-whisper and parakeet-mlx read from,
so a download here is a download for the pipeline. Status never touches the network.
"""
import importlib.util
import json
import os
import sys
import threading
import time

MODELS = (
    {"id": "whisper-large-v3-turbo", "label": "Whisper large-v3-turbo", "role": "first pass, vote",
     "repo": "mlx-community/whisper-large-v3-turbo", "weights": ("safetensors", "npz"), "bytes": 1_613_977_612,
     "license": "MIT", "required": True, "kind": "hf"},
    {"id": "parakeet-ultra", "label": "Parakeet-ultra", "role": "second opinion, word timing",
     "repo": "selcukkubur/parakeet-ultra-mlx", "weights": ("safetensors",), "bytes": 1_254_184_462,
     "license": "CC-BY-4.0", "required": True, "kind": "hf"},
    {"id": "whisper-large-v3", "label": "Whisper large-v3", "role": "tiebreak on disputed spans",
     "repo": "mlx-community/whisper-large-v3-mlx", "weights": ("safetensors", "npz"), "bytes": 3_083_520_416,
     "license": "MIT", "required": True, "kind": "hf"},
    {"id": "silero-vad", "label": "Silero VAD", "role": "speech detection",
     "package": "silero_vad", "bytes": 2_000_000, "license": "MIT", "required": True, "kind": "package",
     "hint": "bundled with the silero-vad pip package (pip install -r requirements.txt)"},
)
BY_ID = {m["id"]: m for m in MODELS}
MIN_WEIGHT_SHARE = 0.9  # a weights file smaller than this share of the expected size is a partial download


def hf_hub_dir():
    from huggingface_hub import constants
    return constants.HF_HUB_CACHE


def _snapshots(repo, hub=None):
    root = os.path.join(hub or hf_hub_dir(), "models--" + repo.replace("/", "--"), "snapshots")
    try:
        return [os.path.join(root, d) for d in sorted(os.listdir(root))]
    except OSError:
        return []


def weights_on_disk(model, hub=None):
    """Bytes of the largest complete-looking weights file across the repo's snapshots (0 = none)."""
    best = 0
    for snap in _snapshots(model["repo"], hub):
        for name in os.listdir(snap):
            if name.rsplit(".", 1)[-1] in model["weights"] and not name.endswith(".index.json"):
                try:
                    best = max(best, os.path.getsize(os.path.join(snap, name)))  # follows the blob symlink
                except OSError:
                    pass  # dangling link: the blob is missing
    return best


def entry(model, hub=None):
    out = {k: model[k] for k in ("id", "label", "role", "license", "required", "kind", "bytes")}
    if model["kind"] == "package":
        present = importlib.util.find_spec(model["package"]) is not None
        out.update(present=present, hint=model["hint"], have=model["bytes"] if present else 0)
    else:
        have = weights_on_disk(model, hub)
        out.update(repo=model["repo"], have=have, present=have >= MIN_WEIGHT_SHARE * model["bytes"])
    return out


def status(hub=None):
    rows = [entry(m, hub) for m in MODELS]
    missing = [r["id"] for r in rows if r["required"] and not r["present"]]
    return {"ready": not missing, "missing": missing, "models": rows, "cache": hub or hf_hub_dir()}


# ---------------------------------------------------------------- download

class Progress:
    """Aggregates the byte progress of every file bar huggingface_hub opens into one {done, total} stream."""

    def __init__(self, emit, model_id, expected, min_interval=0.25):
        self.emit, self.id, self.expected, self.min_interval = emit, model_id, expected, min_interval
        self.bars, self.lock, self.last = {}, threading.Lock(), 0.0

    def tqdm_class(self):
        outer = self
        from huggingface_hub.utils import tqdm as hf_tqdm

        class Bar(hf_tqdm):
            def __init__(self, *a, **kw):
                kw["disable"] = False  # we want the updates; we print nothing ourselves
                kw["file"] = open(os.devnull, "w")
                super().__init__(*a, **kw)
                outer.update(self)

            def update(self, n=1):
                r = super().update(n)
                outer.update(self)
                return r

        return Bar

    def update(self, bar):
        if getattr(bar, "unit", "") != "B":
            return  # the "files" bar counts items, not bytes
        with self.lock:
            self.bars[id(bar)] = (bar.n or 0, bar.total or 0)
            now = time.time()
            if now - self.last < self.min_interval:
                return
            self.last = now
            self.flush()

    def flush(self):
        done = sum(n for n, _ in self.bars.values())
        total = max(self.expected, sum(t for _, t in self.bars.values()))
        self.emit({"type": "progress", "id": self.id, "done": min(done, total), "total": total})


def download(model_id, emit, snapshot_download=None, hub=None):
    """Fetch one model; emits start/progress/done or error. Returns True on success."""
    model = BY_ID.get(model_id)
    if model is None:
        emit({"type": "error", "id": model_id, "error": f"unknown model {model_id!r}"})
        return False
    if model["kind"] == "package":
        emit({"type": "error", "id": model_id, "error": model["hint"]})
        return False
    emit({"type": "start", "id": model_id, "total": model["bytes"]})
    try:
        if snapshot_download is None:
            from huggingface_hub import snapshot_download
        progress = Progress(emit, model_id, model["bytes"])
        snapshot_download(model["repo"], tqdm_class=progress.tqdm_class())
        progress.flush()
    except Exception as err:  # noqa: BLE001 (network, disk full, auth...: tell the user, keep the rest alive)
        emit({"type": "error", "id": model_id, "error": f"{type(err).__name__}: {err}"[:300]})
        return False
    if not entry(model, hub)["present"]:
        emit({"type": "error", "id": model_id, "error": "download finished but the weights file is incomplete"})
        return False
    emit({"type": "done", "id": model_id})
    return True


def cmd_download(ids):
    def emit(event):
        print(json.dumps(event), flush=True)
    todo = ids or [r["id"] for r in status()["models"] if r["required"] and not r["present"] and r["kind"] == "hf"]
    ok = all([download(i, emit) for i in todo])
    return 0 if ok else 1


def main(argv):
    cmd = argv[0] if argv else "status"
    if cmd == "status":
        st = status()
        if "--json" in argv:
            print(json.dumps(st))
        else:
            for r in st["models"]:
                print(f"{'✓' if r['present'] else '✗'} {r['id']:<24} {r['have'] / 1e9:5.2f} / {r['bytes'] / 1e9:4.2f} GB"
                      f"{'  (required)' if r['required'] else ''}")
        return 0 if st["ready"] else 1
    if cmd == "download":
        return cmd_download([a for a in argv[1:] if not a.startswith("-")])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
