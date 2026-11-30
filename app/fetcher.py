"""Fetch media from a link with a local yt-dlp: probe the link, download a small video.
yt-dlp is found via $YT_DLP, then PATH, then `python -m yt_dlp`. No site-specific arguments.
Users are responsible for complying with the terms of the sites they fetch from."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from typing import Callable

from lib import classify_probe, download_fraction, ytdlp_failure
from procs import Ran, run_process

MISSING = "yt-dlp not found: pip install yt-dlp, or set YT_DLP to its path."
# Small video: plays in the browser, and the runner extracts its audio itself.
VIDEO_FORMAT = ("bv*[height<=480][ext=mp4]+ba[ext=m4a]/b[height<=480][ext=mp4]/"
                "bv*[height<=480]+ba/b[height<=480]/b")


def js_runtime_args(which: Callable[[str], str | None] = shutil.which) -> list[str]:
    """Some sites need a JavaScript runtime to extract. yt-dlp enables only deno by default: use node when that is what we have."""
    if which("deno") or not which("node"):
        return []
    return ["--js-runtimes", "node"]


class FetchError(Exception):
    pass


def resolve_ytdlp(env: dict[str, str] | None = None) -> list[str] | None:
    """Command prefix that runs yt-dlp, or None when it is not installed."""
    env = os.environ if env is None else env
    override = env.get("YT_DLP")
    if override:
        return [override]
    found = shutil.which("yt-dlp")
    if found:
        return [found]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    return None


def probe_argv(cmd: list[str], url: str) -> list[str]:
    return [*cmd, *js_runtime_args(), "--flat-playlist", "--skip-download", "--no-warnings", "-J", url]


def download_argv(cmd: list[str], url: str, dest_stem: str) -> list[str]:
    """dest_stem: path without extension; yt-dlp adds the real one."""
    return [*cmd, *js_runtime_args(), "--no-playlist", "--no-warnings", "--newline", "-f", VIDEO_FORMAT,
            "--merge-output-format", "mp4", "-o", f"{dest_stem}.%(ext)s", url]


def _need(cmd: list[str] | None) -> list[str]:
    if not cmd:
        raise FetchError(MISSING)
    return cmd


def _run(argv: list[str], **kw) -> Ran:
    try:
        return run_process(argv, **kw)
    except FileNotFoundError:
        raise FetchError(MISSING) from None


def probe(url: str, cmd: list[str] | None = None) -> dict:
    """classify_probe() of the link: {"kind": "single", "meta": …} or {"kind": "rejected", "reason": …}."""
    ran = _run(probe_argv(_need(cmd or resolve_ytdlp()), url))
    if ran.code != 0:
        raise FetchError(ytdlp_failure(ran.stderr))
    try:
        return classify_probe(json.loads("".join(ran.stdout)))
    except ValueError:
        raise FetchError("Could not read this link.") from None


def download(url: str, dest_stem: str, on_progress: Callable[[float], None] | None = None,
             cmd: list[str] | None = None) -> None:
    def on_line(line: str) -> None:
        fraction = download_fraction(line)
        if fraction is not None and on_progress:
            on_progress(fraction)

    ran = _run(download_argv(_need(cmd or resolve_ytdlp()), url, dest_stem), on_line=on_line)
    if ran.code != 0:
        raise FetchError(ytdlp_failure(ran.stderr + ran.stdout))
