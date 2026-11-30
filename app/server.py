#!/usr/bin/env python3
"""Transcription web UI: one link (or file) in, streamed subtitles out. Stdlib only.

Run: python app/server.py        (binds $HOST:$PORT, default 0.0.0.0:4331)

  link   → yt-dlp (fetcher.py) → media          upload → media (POST /api/uploads, raw body)
         → pipeline/run_ab_engine.py (passes 1,2,3 + word-turbofb-tb, generic mode + your terms)
         → SRT streamed to the browser after each pass
  ✨ suggest   → `claude -p` (WebSearch/WebFetch only) proposes priming terms (optional: needs the claude CLI)
  ↻ retranscribe → runner again with --force-pass 3: turbo + parakeet come from cache

Environment: SUBGEN_DATA (data root, default <repo>/data), PORT, HOST, SUBGEN_PYTHON (interpreter for the
pipeline, default: this one), YT_DLP, SUGGEST_MODEL (default haiku), SUBGEN_NO_SUGGEST=1,
SUBGEN_MAX_UPLOAD_MB (default 4096).
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetcher  # noqa: E402
import lib  # noqa: E402
from procs import run_process  # noqa: E402

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DATA = Path(os.environ.get("SUBGEN_DATA") or ROOT / "data").resolve()
MEDIA = DATA / "media"
RUNS = DATA / "runs"
WEB_DATA = DATA / "webui"
STATIC = APP / "static"
PYTHON = os.environ.get("SUBGEN_PYTHON") or sys.executable
RUNNER = ROOT / "pipeline" / "run_ab_engine.py"
MODELS_CLI = ROOT / "pipeline" / "models.py"
SCALES_FILE = WEB_DATA / "stage-scales.json"
RUNS_LOG = WEB_DATA / "stage-runs.jsonl"

PASSES = "1,2,3"
VOTE = "word-turbofb-tb"
RUN_CAP_S = 4 * 60 * 60
RETAIN_S = 2 * 60 * 60  # media + caches kept this long, for retranscribe
SUGGEST_MODEL = os.environ.get("SUGGEST_MODEL", "haiku")
SUGGEST_CAP_S = 200
SUGGEST_CWD = Path(tempfile.gettempdir()) / "subgen-suggest"  # neutral cwd: no project instructions
SUGGEST_TOOLS = "WebSearch,WebFetch"  # both modes may search online
TRANSCRIPT_CAP = 60_000
MAX_UPLOAD = int(float(os.environ.get("SUBGEN_MAX_UPLOAD_MB", "4096")) * 1024 * 1024)
UUID_PREFIX = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


# ---- optional tools ----------------------------------------------------------------

def capabilities() -> dict[str, Any]:
    ytdlp = fetcher.resolve_ytdlp() is not None
    claude = shutil.which("claude") is not None
    suggest = claude and not os.environ.get("SUBGEN_NO_SUGGEST")
    caps: dict[str, Any] = {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "ytdlp": ytdlp,
        "claude": claude,
        "afconvert": shutil.which("afconvert") is not None,
        "suggest": suggest,
    }
    if not ytdlp:
        caps["ytdlpHint"] = fetcher.MISSING
    if not suggest:
        caps["suggestHint"] = suggest_unavailable()
    return caps


def suggest_unavailable() -> str:
    if os.environ.get("SUBGEN_NO_SUGGEST"):
        return "Suggestions are disabled (SUBGEN_NO_SUGGEST)."
    return "Suggestions need the `claude` CLI, which was not found on PATH."


def models_status() -> dict[str, Any] | None:
    """Parsed `pipeline/models.py status --json`, or None when the CLI is missing or fails."""
    if not MODELS_CLI.is_file():
        return None
    try:
        ran = run_process([PYTHON, str(MODELS_CLI), "status", "--json"], timeout=30, env=runner_env())
        data = json.loads("".join(ran.stdout))
    except (OSError, ValueError):
        return None
    return data if ran.code == 0 and isinstance(data, dict) else None


def models_ready() -> dict[str, Any]:
    """{"ready": bool, "missing": [...]}. No models CLI, or it fails: assume ready."""
    data = models_status()
    if data is None or not isinstance(data.get("ready"), bool):
        return {"ready": True, "missing": []}
    return {"ready": data["ready"], "missing": list(data.get("missing") or [])}


_downloading = threading.Lock()  # one model download at a time


def stream_model_download(ids: list[str], send: Callable[[dict[str, Any]], None], abort: threading.Event) -> None:
    """Relay `pipeline/models.py download [ids]` stdout (one JSON event per line) to `send`; ends with {"type":"end"}."""
    import subprocess
    proc = subprocess.Popen([PYTHON, str(MODELS_CLI), "download", *ids], env=runner_env(), cwd=str(ROOT),
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    stderr_tail: list[str] = []
    threading.Thread(target=lambda: [stderr_tail.append(x.strip()) for x in iter(proc.stderr.readline, "") if x.strip()],
                     daemon=True).start()
    threading.Thread(target=lambda: (abort.wait(), proc.poll() is None and proc.kill()), daemon=True).start()
    for raw in iter(proc.stdout.readline, ""):
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
            send(event if isinstance(event, dict) else {"type": "log", "text": line})
        except ValueError:
            send({"type": "log", "text": line})
    code = proc.wait()
    proc.stdout.close()
    if code != 0 and not abort.is_set():
        send({"type": "error", "error": (stderr_tail[-1] if stderr_tail else f"exit code {code}")})
    send({"type": "end", "ok": code == 0})


def runner_env() -> dict[str, str]:
    return {**os.environ, "SUBGEN_DATA": str(DATA)}


# ---- job state ---------------------------------------------------------------------

@dataclass
class Job:
    id: str
    url: str
    language: str
    source: str  # "link" | "upload"
    status: str  # probing | downloading | ready | transcribing | done | failed
    fetch_only: bool
    prime: str = ""
    title: str = ""
    meta: dict[str, Any] | None = None
    media_file: Path | None = None
    media_ready: bool = False
    runs: int = 0
    milestones: list[dict[str, Any]] = field(default_factory=list)
    stage: str = "probe"
    percent: int = 0
    eta_sec: int | None = None
    run_mode: str = "first"  # first | redo | last
    run_base: int = 0
    timing_stage: str | None = None
    stage_started_at: float = 0.0
    stage_log: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    notice: str | None = None
    audio_seconds: float | None = None
    started_at: float = field(default_factory=time.time)
    transcribe_started_at: float | None = None
    transcribe_ended_at: float | None = None
    gpu_busy: bool = False
    retained: bool = False
    expires_at: float = 0.0
    expiry: threading.Timer | None = None
    cues: list[dict[str, Any]] = field(default_factory=list)
    srt: str | None = None
    srt_mtime: int = 0
    polling: threading.Lock = field(default_factory=threading.Lock)
    listeners: set = field(default_factory=set)
    lock: threading.RLock = field(default_factory=threading.RLock)


jobs: dict[str, Job] = {}
_active_lock = threading.Lock()
active: Job | None = None  # one transcription at a time: one GPU
_suggesting = threading.Lock()  # one `claude -p` at a time
scales: dict[str, float] = {}


def claim(job: Job) -> bool:
    global active
    with _active_lock:
        if active is not None:
            return False
        active = job
        return True


def release() -> None:
    global active
    with _active_lock:
        active = None


def prime_path(job: Job) -> Path:
    return MEDIA / f"{job.id}.prime.txt"


def srt_path(job: Job) -> Path:
    return RUNS / f"{job.id}.ab-engine.{job.language}.srt"


def set_stage(job: Job, stage: str, fraction: float) -> None:
    job.stage = stage
    job.percent = lib.stage_percent(stage, fraction)


# ---- optimistic progress -------------------------------------------------------------
# Every stage's duration is estimated from the audio length (lib.py) and scaled by what earlier runs
# on this machine really took, so the bar moves smoothly instead of jumping from stage to stage.

def load_scales() -> dict[str, float]:
    try:
        data = json.loads(SCALES_FILE.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if isinstance(v, (int, float)) and 0.25 <= v <= 4}
    except (OSError, ValueError, AttributeError):
        return {}


def save_scales() -> None:
    try:
        WEB_DATA.mkdir(parents=True, exist_ok=True)
        SCALES_FILE.write_text(json.dumps(scales, indent=1), encoding="utf-8")
    except OSError:
        pass


def map_stages(job: Job) -> list[str]:
    """Stages drawn on the map: a "last step" run only shows the tail."""
    return ["disputes", "tiebreak"] if job.run_mode == "last" else lib.RUN_STAGES["full"]


def refresh_progress(job: Job) -> None:
    if job.status != "transcribing" or not job.timing_stage:
        return
    progress = lib.runner_progress(
        stages=lib.RUN_STAGES["last"] if job.run_mode == "last" else lib.RUN_STAGES["full"],
        stage=job.timing_stage,
        elapsed_in_stage=time.time() - job.stage_started_at,
        audio_seconds=job.audio_seconds or 300,
        scales=scales,
        base=job.run_base,
    )
    if not progress:
        return
    job.percent = max(job.percent, progress["percent"])  # never backwards within a run
    job.eta_sec = progress["etaSec"]


def enter_stage(job: Job, stage: str) -> None:
    """A runner stage started (its heartbeat line). The map only advances through the stages it draws."""
    if job.timing_stage == stage:
        return
    job.timing_stage = stage
    job.stage_started_at = time.time()
    job.stage_log.append({"stage": stage, "at": job.stage_started_at})
    if stage in map_stages(job):
        job.stage = stage
    refresh_progress(job)


def learn_from_run(job: Job) -> None:
    """After a finished run: how long each stage took, relative to what the model expected."""
    global scales
    if not job.audio_seconds or not job.stage_log:
        return
    end = job.transcribe_ended_at or time.time()
    observed = [{"stage": e["stage"],
                 "seconds": ((job.stage_log[i + 1]["at"] if i + 1 < len(job.stage_log) else end) - e["at"])}
                for i, e in enumerate(job.stage_log)]
    scales = lib.learn_scales(scales, observed, job.audio_seconds)
    save_scales()
    line = json.dumps({"audio": round(job.audio_seconds), "mode": job.run_mode, "stages": observed})
    try:  # raw observations, so the default costs in lib.py can be refitted from real runs
        WEB_DATA.mkdir(parents=True, exist_ok=True)
        with open(RUNS_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def snapshot(job: Job) -> dict[str, Any]:
    now = time.time()
    transcribe_end = job.transcribe_ended_at or now
    transcribe_sec = (transcribe_end - job.transcribe_started_at) if job.transcribe_started_at else 0
    finished = job.status in ("done", "failed")
    running_eta = job.status == "transcribing" and job.eta_sec is not None
    return {
        "fetchOnly": job.fetch_only,
        "settled": finished or job.status == "ready",  # nothing is running: the page can stop listening
        "id": job.id,
        "url": job.url,
        "source": job.source,
        "upload": job.source == "upload",
        "language": job.language,
        "status": job.status,
        "title": job.title,
        "prime": job.prime,
        "stage": job.stage,
        "stageLabel": lib.stage_label(job.stage),
        "percent": job.percent,
        "etaSec": job.eta_sec if job.status == "transcribing" else None,
        "error": job.error,
        "notice": job.notice,
        "elapsedSec": round(now - job.started_at),
        "audioSeconds": job.audio_seconds,
        # while running: the projected speed over the whole run (stable), not audio ÷ time so far (inflated early)
        "realtime": lib.realtime_factor(job.audio_seconds, transcribe_sec + job.eta_sec if running_eta else transcribe_sec),
        "finished": finished,
        # keyed on the media still existing, not on `retained`: that flag flips just after the last event
        "canRetranscribe": finished and job.media_ready,
        "hasMedia": job.media_ready,
        "runs": job.runs,
    }


def emit(job: Job, event: str) -> None:
    if event == "state":
        data: Any = snapshot(job)
    elif event == "meta":
        data = {**job.meta, "url": job.url} if job.meta else None
    else:
        data = list(job.milestones)
    with job.lock:
        listeners = list(job.listeners)
    for send in listeners:
        send(event, data)


def fail(job: Job, error: str) -> None:
    job.status = "failed"
    job.error = error
    emit(job, "state")


def poll_srt(job: Job) -> None:
    """Reads the runner's SRT whenever it changes: this is the live stream."""
    if not job.polling.acquire(blocking=False):
        return
    try:
        path = srt_path(job)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return
        if mtime == job.srt_mtime:
            return
        job.srt_mtime = mtime
        job.srt = path.read_text(encoding="utf-8", errors="replace")
        job.cues = lib.parse_srt(job.srt)
        record_milestone(job)
    finally:
        job.polling.release()


def record_milestone(job: Job) -> None:
    info = lib.describe_milestone(job.runs, lib.srt_pass(job.srt or ""))
    milestone = {**info, "atSec": round(time.time() - job.started_at), "cues": job.cues}
    at = next((i for i, m in enumerate(job.milestones) if m["id"] == info["id"]), -1)
    if at >= 0:
        job.milestones[at] = milestone
    else:
        job.milestones.append(milestone)
    emit(job, "milestones")


def poll_srt_final(job: Job) -> None:
    while job.polling.locked():  # let an in-flight read land first
        time.sleep(0.05)
    poll_srt(job)


def tick(job: Job) -> None:
    if job.status == "transcribing":
        refresh_progress(job)
        poll_srt(job)
    emit(job, "state")


# ---- artifacts: kept for retranscribe, then swept ---------------------------------

def remove_artifacts(job_id: str) -> None:
    for directory in (MEDIA, RUNS):
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            if name.startswith(job_id):
                target = directory / name
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    try:
                        target.unlink()
                    except OSError:
                        pass


def sidecar_path(job_id: str) -> Path:
    return MEDIA / f"{job_id}.job.json"


def job_record(job: Job) -> dict[str, Any]:
    """What survives a server restart: enough to show the finished job and to re-run it."""
    return {
        "id": job.id, "url": job.url, "language": job.language, "source": job.source, "status": job.status,
        "fetch_only": job.fetch_only, "prime": job.prime, "title": job.title, "meta": job.meta, "runs": job.runs,
        "milestones": job.milestones, "audio_seconds": job.audio_seconds, "error": job.error, "notice": job.notice,
        "started_at": job.started_at, "transcribe_started_at": job.transcribe_started_at,
        "transcribe_ended_at": job.transcribe_ended_at, "expires_at": job.expires_at,
    }


def job_from_record(rec: dict[str, Any], media_file: Path) -> Job:
    keys = ("id", "url", "language", "source", "status", "fetch_only", "prime", "title", "meta", "runs", "milestones",
            "audio_seconds", "error", "notice", "started_at", "transcribe_started_at", "transcribe_ended_at", "expires_at")
    job = Job(**{k: rec[k] for k in keys if k in rec})
    job.media_file, job.media_ready = media_file, True
    job.percent = 100 if job.status == "done" else 0
    return job


def save_job(job: Job) -> None:
    path = sidecar_path(job.id)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(job_record(job), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # persistence is best-effort: the job still works until the server stops


def restore_jobs() -> None:
    """Re-adopt jobs left on disk by a previous run, unless they expired or lost their media."""
    try:
        names = sorted(os.listdir(MEDIA))
    except OSError:
        return
    for name in names:
        if not name.endswith(".job.json"):
            continue
        try:
            rec = json.loads((MEDIA / name).read_text(encoding="utf-8"))
            job_id = rec["id"]
            media = find_media(Job(id=job_id, url="", language="", source="", status="", fetch_only=False))
            left = rec.get("expires_at", 0) - time.time()
            if media is None or left <= 0 or not UUID_PREFIX.match(job_id):
                remove_artifacts(job_id)
                continue
            job = job_from_record(rec, media)
            final = srt_path(job)
            if final.exists():
                job.srt = final.read_text(encoding="utf-8", errors="replace")
                job.cues, job.srt_mtime = lib.parse_srt(job.srt), final.stat().st_mtime_ns
        except (OSError, ValueError, KeyError, TypeError):
            continue
        jobs[job.id] = job
        retain(job, left)


def discard(job: Job) -> None:
    if job.expiry:
        job.expiry.cancel()
    job.expiry = None
    job.retained = False
    job.media_file = None
    job.media_ready = False
    remove_artifacts(job.id)


def retain(job: Job, seconds: float = RETAIN_S) -> None:
    job.retained = True
    job.expires_at = time.time() + seconds
    if job.expiry:
        job.expiry.cancel()
    job.expiry = threading.Timer(seconds, discard, args=(job,))
    job.expiry.daemon = True
    job.expiry.start()
    save_job(job)


def sweep_orphans() -> None:
    """Anything of ours left on disk that no restored job owns is an orphan."""
    for directory, only_uuid in ((MEDIA, False), (RUNS, True)):
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            if only_uuid and not UUID_PREFIX.match(name):
                continue
            if any(name.startswith(job_id) for job_id in jobs):
                continue
            target = directory / name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target, ignore_errors=True)
            else:
                try:
                    target.unlink()
                except OSError:
                    pass


# ---- pipeline -----------------------------------------------------------------------

def find_media(job: Job) -> Path | None:
    try:
        names = sorted(os.listdir(MEDIA))
    except OSError:
        return None
    for name in names:
        if name.startswith(f"{job.id}.") and lib.media_extension(name):
            return MEDIA / name
    return None


def audio_duration(file: Path) -> float | None:
    """Seconds, from ffprobe, else macOS afinfo; None when neither can tell."""
    if shutil.which("ffprobe"):
        try:
            ran = run_process(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(file)])
            seconds = float("".join(ran.stdout).strip())
            if seconds > 0:
                return seconds
        except (OSError, ValueError):
            pass
    if shutil.which("afinfo"):
        try:
            ran = run_process(["afinfo", str(file)])
            for line in ran.stdout:
                if "estimated duration" in line.lower():
                    seconds = float(line.split(":", 1)[1].replace("sec", "").strip())
                    if seconds > 0:
                        return seconds
        except (OSError, ValueError, IndexError):
            pass
    return None


def make_playable(job: Job) -> None:
    """Browsers only play H.264/AAC everywhere. Convert anything else, and move the index to the front.
    Needs ffmpeg + ffprobe; without them the original is kept (the browser may not play mkv/webm)."""
    file = job.media_file
    if not file or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return
    probe = run_process(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "json", str(file)])
    try:
        streams = json.loads("".join(probe.stdout)).get("streams") or []
    except ValueError:
        streams = []

    def codec(kind: str) -> str | None:
        return next((s.get("codec_name") for s in streams if s.get("codec_type") == kind), None)

    plan = lib.play_plan(codec("video"), codec("audio"))
    if plan == "keep":
        return
    out = MEDIA / f"{job.id}.play.mp4"
    encode = (["-c", "copy"] if plan == "remux" else
              ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-vf", "scale=-2:'min(480,ih)'",
               "-c:a", "aac", "-b:a", "128k"])
    ran = run_process(["ffmpeg", "-y", "-v", "error", "-i", str(file), *encode, "-movflags", "+faststart", str(out)])
    if ran.code != 0:
        out.unlink(missing_ok=True)
        return  # keep the original: something is better than nothing
    final = MEDIA / f"{job.id}.mp4"
    file.unlink(missing_ok=True)
    os.replace(out, final)
    job.media_file = final


def run_transcribe(job: Job, mode: str, base: int) -> None:
    """One runner invocation over the media.
    first: normal run. redo: everything again, ignoring caches (--force-pass 1).
    last: only the final pass (--force-pass 3): turbo and parakeet come from cache, so it takes seconds."""
    before = lib.to_transcript(job.cues)
    job.status = "transcribing"
    job.error = None
    job.notice = None
    job.gpu_busy = False
    job.transcribe_started_at = time.time()
    job.transcribe_ended_at = None
    job.run_mode = mode
    job.run_base = base
    job.stage = "disputes" if mode == "last" else "extract"
    job.percent = base
    job.eta_sec = None
    job.timing_stage = None
    job.stage_log = []
    enter_stage(job, "extract")  # every run starts by extracting the audio

    MEDIA.mkdir(parents=True, exist_ok=True)
    prime_path(job).write_text(job.prime, encoding="utf-8")  # always generic mode, even for empty priming
    argv = [PYTHON, str(RUNNER), "--input", str(job.media_file or ""), "--passes", PASSES, "--vote", VOTE,
            "--prime-file", str(prime_path(job)), "--language", job.language]
    if mode == "redo":
        argv += ["--force-pass", "1"]
    if mode == "last":
        argv += ["--force-pass", "3"]

    def on_line(line: str) -> None:
        event = lib.parse_runner_line(line)
        if event and event["type"] == "stage":
            enter_stage(job, event["stage"])
        elif event and event["type"] == "busy":
            job.gpu_busy = True

    try:
        ran = run_process(argv, timeout=RUN_CAP_S, on_line=on_line, env=runner_env(), cwd=str(ROOT))
    except OSError as err:
        job.transcribe_ended_at = time.time()
        return fail(job, f"Could not start the pipeline ({PYTHON}): {err}")
    job.transcribe_ended_at = time.time()

    if job.gpu_busy:
        return fail(job, "The GPU is busy with another transcription run. Try again later.")
    if ran.code != 0:
        return fail(job, lib.runner_failure(ran.stdout + ran.stderr))
    poll_srt_final(job)
    if job.srt is None:
        return fail(job, "The run finished but produced no subtitles.")
    if mode != "first" and lib.to_transcript(job.cues) == before:
        job.notice = "Same subtitles as before: these terms changed nothing (or the quality gate kept the old result)."
    job.status = "done"
    job.percent = 100
    learn_from_run(job)
    emit(job, "state")


def supervise(job: Job, work: Callable[[], None]) -> None:
    """Runs `work` with the 1 s state ticker on; marks the artifacts retained or discards them."""
    stop = threading.Event()

    def ticker() -> None:
        while not stop.wait(1.0):
            try:
                tick(job)
            except Exception:  # noqa: BLE001 (a failed tick must not stop the ticker)
                pass

    threading.Thread(target=ticker, daemon=True).start()
    try:
        work()
    except fetcher.FetchError as err:
        fail(job, str(err))
    except Exception as err:  # noqa: BLE001
        fail(job, str(err) or type(err).__name__)
    finally:
        stop.set()
        if job.media_file:
            retain(job)
        else:
            discard(job)
        release()


def ingest(job: Job) -> None:
    """Shared tail of a fetch: the media file is on disk. Make it playable, learn its length, then stop
    (Fetch) or transcribe."""
    make_playable(job)
    job.media_ready = True
    job.audio_seconds = audio_duration(job.media_file) if job.media_file else None
    if job.meta and job.meta.get("duration") is None and job.audio_seconds:
        job.meta = {**job.meta, "duration": job.audio_seconds}  # some extractors report none
        emit(job, "meta")
    if job.fetch_only:
        job.status = "ready"
        set_stage(job, "extract", 0)
        emit(job, "state")
        return
    emit(job, "state")  # lets the page show the player while transcription runs
    run_transcribe(job, "first", 10)  # the fetch took the first 10%


def execute_link(job: Job) -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    set_stage(job, "probe", 0)
    probe = fetcher.probe(job.url)
    if probe["kind"] == "rejected":
        return fail(job, probe["reason"])
    job.meta = probe["meta"]
    job.title = probe["meta"]["title"]
    emit(job, "meta")

    job.status = "downloading"
    set_stage(job, "download", 0)

    def on_progress(fraction: float) -> None:
        # video and audio download one after the other: never move the bar backwards
        job.percent = max(job.percent, lib.stage_percent("download", fraction))

    fetcher.download(job.url, str(MEDIA / job.id), on_progress)
    job.media_file = find_media(job)
    if not job.media_file:
        return fail(job, "Download finished but no media file appeared.")
    ingest(job)


def execute_upload(job: Job) -> None:
    """The file is already in MEDIA (streamed by the upload route)."""
    job.media_file = find_media(job)
    if not job.media_file:
        return fail(job, "The upload did not produce a media file.")
    set_stage(job, "download", 1)
    emit(job, "state")
    ingest(job)


def new_job(*, url: str, language: str, prime: str, fetch_only: bool, source: str, job_id: str | None = None) -> Job:
    for old in list(jobs.values()):
        if old.retained:  # one retained job at a time
            discard(old)
    job = Job(id=job_id or str(uuid.uuid4()), url=url, language=language, source=source,
              status="probing" if source == "link" else "downloading", fetch_only=fetch_only, prime=prime)
    jobs[job.id] = job
    return job


def start_job(job: Job, work: Callable[[Job], None]) -> None:
    threading.Thread(target=supervise, args=(job, lambda: work(job)), daemon=True).start()


def start_run(job: Job, prime: str, mode: str) -> None:
    if job.expiry:
        job.expiry.cancel()
    job.expiry = None
    job.retained = False
    job.prime = prime
    job.fetch_only = False
    if mode == "first":
        job.started_at = time.time()  # a fetched job: times count from the transcription
    else:
        job.runs += 1  # milestones are numbered per extra run; their times keep counting from the start
    threading.Thread(target=supervise, args=(job, lambda: run_transcribe(job, mode, 0)), daemon=True).start()


# ---- ✨ suggest priming terms with `claude -p` -------------------------------------

def stream_suggestion(mode: str, url: str, current: str, language: str, job: Job | None,
                      send: Callable[[dict[str, Any]], None], abort: threading.Event) -> None:
    meta = job.meta if job else None
    if not meta:
        send({"type": "status", "text": "Reading the page details…", "percent": 3})
        probe = fetcher.probe(url)
        if probe["kind"] == "rejected":
            raise RuntimeError(probe["reason"])
        meta = probe["meta"]
    transcript = lib.to_transcript(job.cues)[:TRANSCRIPT_CAP] if mode == "transcript" and job else ""
    SUGGEST_CWD.mkdir(parents=True, exist_ok=True)
    send({"type": "status", "text": "Starting Claude…", "percent": lib.suggest_percent(tools=0, lines=0, done=False)})

    state: dict[str, Any] = {"tools": 0, "written": "", "shown": "", "result": None}

    def on_line(line: str) -> None:
        for event in lib.parse_claude_line(line):
            if event["kind"] == "tool":
                state["tools"] += 1
                send({"type": "status", "text": event["label"],
                      "percent": lib.suggest_percent(tools=state["tools"], lines=0, done=False)})
            elif event["kind"] == "text":
                state["written"] += event["delta"]
                terms = lib.partial_terms(state["written"])
                if terms == "" or terms == state["shown"]:
                    continue
                state["shown"] = terms
                send({"type": "terms", "text": terms})
                send({"type": "status", "text": "Writing the list…",
                      "percent": lib.suggest_percent(tools=state["tools"], lines=len(terms.split("\n")), done=False)})
            else:
                state["result"] = event

    prompt = lib.build_suggest_prompt(mode=mode, url=url, meta=meta, transcript=transcript, current=current,
                                      language=language)
    ran = run_process(
        ["claude", "-p", "--model", SUGGEST_MODEL, "--tools", SUGGEST_TOOLS, "--allowedTools", SUGGEST_TOOLS,
         "--no-session-persistence", "--output-format", "stream-json", "--verbose", "--include-partial-messages"],
        stdin=prompt, timeout=SUGGEST_CAP_S, cwd=str(SUGGEST_CWD), abort=abort, on_line=on_line)
    result = state["result"]
    final = lib.extract_terms(result["text"] if result else state["written"])
    if final and not (result and result["isError"]):
        return send({"type": "done", "text": final})
    detail = (ran.stderr[-1] if ran.stderr else ((result["text"] if result else state["written"]).strip()[-200:])) \
        or f"exit code {ran.code}"
    raise RuntimeError(f"Claude returned no term list ({detail}).")


# ---- subtitled video ---------------------------------------------------------------

_subtitling: dict[str, threading.Lock] = {}
_subtitling_guard = threading.Lock()


def build_subtitled(job: Job) -> Path:
    if not job.media_file or not job.srt:
        raise RuntimeError("There is no video or subtitles to combine.")
    srt_file = MEDIA / f"{job.id}.subs.srt"
    out = MEDIA / f"{job.id}.subtitled.mkv"
    srt_file.write_text(lib.to_srt(job.cues), encoding="utf-8")
    lang = lib.SUBTITLE_LANGUAGE.get(job.language, "und")
    title = lib.SUBTITLE_TITLE.get(job.language, job.language)
    ran = run_process([
        "ffmpeg", "-y", "-v", "error", "-i", str(job.media_file), "-i", str(srt_file),
        "-map", "0:v?", "-map", "0:a?", "-map", "1:0", "-c", "copy", "-c:s", "srt",
        "-metadata:s:s:0", f"language={lang}", "-metadata:s:s:0", f"title={title}", "-disposition:s:0", "default",
        str(out)])
    if ran.code != 0:
        raise RuntimeError(ran.stderr[-1] if ran.stderr else "ffmpeg failed")
    return out


# ---- HTTP --------------------------------------------------------------------------

def ascii_name(name: str) -> str:
    return "".join(c if 0x20 <= ord(c) <= 0x7e else "_" for c in name).replace('"', "_").replace("\\", "_")


def attachment(name: str) -> str:
    return f"attachment; filename=\"{ascii_name(name)}\"; filename*=UTF-8''{quote(name, safe='')}"


class Handler(BaseHTTPRequestHandler):
    server_version = "subgen"

    def log_message(self, *args: Any) -> None:  # quiet
        pass

    # -- plumbing
    def send_json(self, body: Any, status: int = 200) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_bytes(self, data: bytes, content_type: str, status: int = 200, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def read_body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("content-length") or 0)
            data = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
        except (ValueError, OSError):
            return {}
        return data if isinstance(data, dict) else {}

    # -- routing
    def do_HEAD(self) -> None:
        self.route()

    def do_GET(self) -> None:
        self.route()

    def do_POST(self) -> None:
        self.route()

    def route(self) -> None:
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as err:  # noqa: BLE001
            try:
                self.send_json({"error": f"{type(err).__name__}: {err}"}, 500)
            except OSError:
                pass

    def dispatch(self) -> None:
        parsed = urlparse(self.path)
        path, method = parsed.path, self.command
        parts = path.split("/")  # "", api, resource, id, action
        api, resource, ident, action = (parts + ["", "", "", ""])[1:5]

        if method == "GET" and path == "/":
            return self.static("index.html", "text/html; charset=utf-8")
        if method == "GET" and path == "/lib.js":
            return self.static("lib.js", "text/javascript; charset=utf-8")
        if method == "GET" and path == "/api/pipeline":
            return self.send_json(lib.PIPELINE)
        if method == "GET" and path == "/api/capabilities":
            return self.send_json({**capabilities(), "languages": lib.LANGUAGES})
        if method == "GET" and path == "/api/models":
            return self.models()
        if method == "POST" and path == "/api/models/download":
            return self.models_download()
        if method == "POST" and path == "/api/jobs":
            return self.create_job()
        if method == "POST" and path == "/api/uploads":
            return self.upload(parse_qs(parsed.query))
        if method == "POST" and path == "/api/suggest":
            return self.suggest()
        if api == "api" and resource == "jobs" and ident and action:
            job = jobs.get(ident)
            if not job:
                return self.send_json({"error": "Unknown job (the server restarted?)"}, 404)
            if method == "POST" and action == "retranscribe":
                return self.retranscribe(job)
            if method == "POST" and action == "transcribe":
                return self.transcribe(job)
            if method == "GET" and action == "events":
                return self.events(job)
            if method in ("GET", "HEAD") and action == "media":
                return self.media(job)
            if method == "GET" and action == "video":
                return self.subtitled(job)
            if method == "GET" and action == "srt":
                return self.file(job, "srt")
            if method == "GET" and action == "txt":
                return self.file(job, "txt")
        self.send_bytes(b"Not found", "text/plain; charset=utf-8", 404)

    def static(self, name: str, content_type: str) -> None:
        try:
            data = (STATIC / name).read_bytes()
        except OSError:
            return self.send_bytes(b"Not found", "text/plain; charset=utf-8", 404)
        self.send_bytes(data, content_type)

    # -- jobs
    def check_language(self, body: dict[str, Any], required: bool) -> str | None:
        language = body.get("language") if isinstance(body.get("language"), str) else lib.DEFAULT_LANGUAGE
        if required and not lib.is_runnable(language):
            self.send_json({"error": f"Unsupported language: {language}."}, 400)
            return None
        return language

    def gate_models(self) -> bool:
        state = models_ready()
        if state["ready"]:
            return True
        missing = ", ".join(state["missing"]) or "unknown"
        self.send_json({"error": f"Models are missing: {missing}. Download them in the Models panel.",
                        "missing": state["missing"]}, 409)
        return False

    def create_job(self) -> None:
        body = self.read_body()
        fetch_only = body.get("fetchOnly") is True
        language = self.check_language(body, not fetch_only)
        if language is None:
            return
        link = lib.check_url(body.get("url"))
        if not link["ok"]:
            return self.send_json({"error": link["error"]}, 400)
        prime = lib.check_prime(body.get("prime"))
        if not prime["ok"]:
            return self.send_json({"error": prime["error"]}, 400)
        if not fetch_only and not self.gate_models():
            return
        if active:
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        job = new_job(url=link["url"], language=language, prime=prime["text"], fetch_only=fetch_only, source="link")
        if not claim(job):
            jobs.pop(job.id, None)
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        start_job(job, execute_link)
        self.send_json({"id": job.id}, 202)

    def upload(self, query: dict[str, list[str]]) -> None:
        def q(key: str, default: str = "") -> str:
            return query.get(key, [default])[0]

        name = unquote(q("name"))
        ext = lib.media_extension(name)
        if not ext:
            return self.send_json({"error": "Unsupported file type. Use: " + ", ".join(sorted(lib.MEDIA_TYPES)) + "."}, 400)
        fetch_only = q("fetchOnly") in ("1", "true")
        language = self.check_language({"language": q("language", lib.DEFAULT_LANGUAGE)}, not fetch_only)
        if language is None:
            return
        prime = lib.check_prime(q("prime"))
        if not prime["ok"]:
            return self.send_json({"error": prime["error"]}, 400)
        length_header = self.headers.get("content-length")
        if length_header is None or not length_header.isdigit():
            return self.send_json({"error": "Send the file as the request body with a Content-Length."}, 411)
        length = int(length_header)
        if length == 0:
            return self.send_json({"error": "The file is empty."}, 400)
        if length > MAX_UPLOAD:
            return self.send_json({"error": f"File too large (max {MAX_UPLOAD // (1024 * 1024)} MB)."}, 413)
        if not fetch_only and not self.gate_models():
            return
        if active:
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        job = new_job(url="", language=language, prime=prime["text"], fetch_only=fetch_only, source="upload")
        if not claim(job):
            jobs.pop(job.id, None)
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        stem = name.rsplit(".", 1)[0].strip() or "upload"
        dest = MEDIA / f"{job.id}.{ext}"
        try:
            MEDIA.mkdir(parents=True, exist_ok=True)
            remaining = length
            with open(dest, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        raise OSError("The upload was cut short.")
                    f.write(chunk)
                    remaining -= len(chunk)
        except OSError as err:
            dest.unlink(missing_ok=True)
            jobs.pop(job.id, None)
            release()
            return self.send_json({"error": str(err)}, 400)
        job.title = stem
        job.meta = {"title": stem, "description": "", "uploader": "", "tags": [], "duration": None}
        start_job(job, execute_upload)
        self.send_json({"id": job.id}, 202)

    def usable_media(self, job: Job) -> bool:
        return bool(job.retained and job.media_file and job.media_file.is_file())

    def transcribe(self, job: Job) -> None:
        """Transcribe a job whose media is already on disk: first run after a Fetch, or a full redo."""
        body = self.read_body()
        language = self.check_language(body, True)
        if language is None:
            return
        prime = lib.check_prime(body.get("prime"))
        if not prime["ok"]:
            return self.send_json({"error": prime["error"]}, 400)
        if not self.gate_models():
            return
        if active:
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        if job.status not in ("ready", "done", "failed") or not self.usable_media(job):
            return self.send_json({"error": "This link is not fetched (or it expired). Fetch it again."}, 410)
        if not claim(job):
            return self.send_json({"error": "A job is already running. Wait for it to finish."}, 409)
        job.language = language
        start_run(job, prime["text"], "first" if job.status == "ready" else "redo")
        self.send_json({"id": job.id}, 202)

    def retranscribe(self, job: Job) -> None:
        prime = lib.check_prime(self.read_body().get("prime"))
        if not prime["ok"]:
            return self.send_json({"error": prime["error"]}, 400)
        if not self.gate_models():
            return
        if active:
            return self.send_json({"error": "A transcription is already running. Wait for it to finish."}, 409)
        if not self.usable_media(job):
            return self.send_json({"error": "The audio expired. Submit the link again."}, 410)
        if not claim(job):
            return self.send_json({"error": "A transcription is already running. Wait for it to finish."}, 409)
        start_run(job, prime["text"], "last")
        self.send_json({"id": job.id}, 202)

    # -- models
    def models(self) -> None:
        data = models_status()
        if data is None:
            return self.send_json({"error": "The models tool (pipeline/models.py) is not available."}, 501)
        self.send_json(data)

    def models_download(self) -> None:
        if not MODELS_CLI.is_file():
            return self.send_json({"error": "The models tool (pipeline/models.py) is not available."}, 501)
        body = self.read_body()
        ids = body.get("ids", [])
        if not isinstance(ids, list) or not all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9._-]+", x) for x in ids):
            return self.send_json({"error": "ids must be a list of model ids."}, 400)
        if active:
            return self.send_json({"error": "A transcription is running. Download models when it has finished."}, 409)
        if not _downloading.acquire(blocking=False):
            return self.send_json({"error": "A model download is already running."}, 409)
        out: queue.Queue = queue.Queue()
        abort = threading.Event()

        def work() -> None:
            try:
                stream_model_download(ids, out.put, abort)
            except Exception as err:  # noqa: BLE001
                out.put({"type": "error", "error": str(err)})
                out.put({"type": "end", "ok": False})
            finally:
                _downloading.release()
                out.put(None)

        threading.Thread(target=work, daemon=True).start()
        self.send_response(200)
        self.send_header("content-type", "application/x-ndjson")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        try:
            while True:
                event = out.get()
                if event is None:
                    break
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            abort.set()  # the page disconnected: stop the download

    # -- suggest
    def suggest(self) -> None:
        body = self.read_body()
        if not capabilities()["suggest"]:
            return self.send_json({"error": suggest_unavailable()}, 501)
        mode = "transcript" if body.get("mode") == "transcript" else "web"
        current = lib.check_prime(body.get("current"))
        if not current["ok"]:
            return self.send_json({"error": current["error"]}, 400)
        job = jobs.get(body["jobId"]) if isinstance(body.get("jobId"), str) else None
        if mode == "transcript":
            if not job or not job.cues:
                return self.send_json({"error": "There is no transcript yet."}, 400)
            url = job.url
        else:
            if job and job.source == "upload":
                return self.send_json({"error": "An uploaded file has no page to research. Use the transcript mode."}, 400)
            link = lib.check_url(body.get("url"))
            if not link["ok"]:
                return self.send_json({"error": link["error"]}, 400)
            url = link["url"]
        language = (job.language if job else None) or (body.get("language") if isinstance(body.get("language"), str) else lib.DEFAULT_LANGUAGE)
        if not _suggesting.acquire(blocking=False):
            return self.send_json({"error": "Claude is already working on a suggestion."}, 409)
        out: queue.Queue = queue.Queue()
        abort = threading.Event()

        def work() -> None:
            try:
                stream_suggestion(mode, url, current["text"], language, job if job and job.url == url else None,
                                  out.put, abort)
            except Exception as err:  # noqa: BLE001
                out.put({"type": "error", "error": str(err)})
            finally:
                _suggesting.release()
                out.put(None)

        threading.Thread(target=work, daemon=True).start()
        self.send_response(200)
        self.send_header("content-type", "application/x-ndjson")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        try:
            while True:
                event = out.get()
                if event is None:
                    break
                self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            abort.set()  # the page disconnected: stop Claude

    # -- streams and files
    def events(self, job: Job) -> None:
        q: queue.Queue = queue.Queue()

        def listener(event: str, data: Any) -> None:
            q.put(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("x-accel-buffering", "no")
        self.end_headers()
        with job.lock:
            job.listeners.add(listener)
        try:
            listener("meta", {**job.meta, "url": job.url} if job.meta else None)
            listener("milestones", list(job.milestones))
            listener("state", snapshot(job))
            while True:
                try:
                    chunk = q.get(timeout=15)
                except queue.Empty:
                    chunk = ": keepalive\n\n"
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with job.lock:
                job.listeners.discard(listener)

    def media(self, job: Job) -> None:
        file = job.media_file if job.media_ready else None
        if not file or not file.is_file():
            return self.send_json({"error": "Media expired."}, 404)
        size = file.stat().st_size
        ctype = lib.MEDIA_TYPES.get(lib.media_extension(file.name) or "", "application/octet-stream")
        rng = lib.parse_range(self.headers.get("range"), size)
        if rng == "invalid":
            self.send_response(416)
            self.send_header("content-range", f"bytes */{size}")
            self.send_header("content-length", "0")
            self.end_headers()
            return
        self.send_response(200 if rng is None else 206)
        self.send_header("content-type", ctype)
        self.send_header("accept-ranges", "bytes")
        start, end = (0, size - 1) if rng is None else (rng["start"], rng["end"])
        if rng is not None:
            self.send_header("content-range", f"bytes {start}-{end}/{size}")
        self.send_header("content-length", str(end - start + 1))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(file, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def file(self, job: Job, kind: str) -> None:
        if job.status != "done":
            return self.send_json({"error": "Not ready yet."}, 409)
        name = lib.download_name(job.title, job.id, f"{job.language}.{kind}")
        if kind == "srt":
            data, ctype = lib.to_srt(job.cues), "application/x-subrip; charset=utf-8"
        else:
            data, ctype = lib.to_transcript(job.cues), "text/plain; charset=utf-8"
        self.send_bytes(data.encode("utf-8"), ctype, extra={"content-disposition": attachment(name)})

    def subtitled(self, job: Job) -> None:
        if not shutil.which("ffmpeg"):
            return self.send_json({"error": "Downloading the video with subtitles needs ffmpeg (not installed). Download the SRT instead."}, 501)
        if job.status != "done" or not job.media_file or not job.srt:
            return self.send_json({"error": "Not ready yet."}, 409)
        with _subtitling_guard:
            guard = _subtitling.setdefault(job.id, threading.Lock())
        try:
            with guard:  # one mux at a time per job; the file stays, a later request rebuilds it
                out = build_subtitled(job)
        except Exception as err:  # noqa: BLE001
            return self.send_json({"error": str(err)}, 500)
        name = lib.download_name(job.title, job.id, f"{job.language}.mkv")
        data = out.read_bytes()
        self.send_bytes(data, "video/x-matroska", extra={"content-disposition": attachment(name)})


def make_server(host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> None:
    global scales
    MEDIA.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    restore_jobs()
    sweep_orphans()
    scales = load_scales()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "4331"))
    server = make_server(host, port)
    print(f"subgen web UI → http://{host}:{server.server_address[1]}  (passes {PASSES}, vote {VOTE}, data {DATA})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
