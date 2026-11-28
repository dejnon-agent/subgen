"""Subprocess helper: run a command, stream its lines, collect stdout/stderr. Stdlib only."""
from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Ran:
    code: int | None
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)


def run_process(argv: list[str], *, on_line: Callable[[str], None] | None = None, timeout: float | None = None,
                stdin: str | None = None, cwd: str | None = None, env: dict[str, str] | None = None,
                abort: threading.Event | None = None) -> Ran:
    """Run argv; every stdout/stderr line goes to on_line as it arrives. Killed on timeout or when `abort` is set.
    A missing executable raises FileNotFoundError (callers turn that into a clear message)."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    ran = Ran(code=None)
    lock = threading.Lock()

    def pump(stream, into: list[str]) -> None:
        for raw in iter(stream.readline, ""):
            for line in raw.replace("\r", "\n").split("\n"):
                if line == "":
                    continue
                into.append(line)
                if on_line:
                    with lock:
                        on_line(line)

    threads = [threading.Thread(target=pump, args=(proc.stdout, ran.stdout), daemon=True),
               threading.Thread(target=pump, args=(proc.stderr, ran.stderr), daemon=True)]
    for t in threads:
        t.start()
    timer = threading.Timer(timeout, proc.kill) if timeout else None
    if timer:
        timer.start()
    if abort is not None:
        threading.Thread(target=lambda: (abort.wait(), proc.poll() is None and proc.kill()), daemon=True).start()
    try:
        if stdin is not None:
            try:
                proc.stdin.write(stdin)
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        ran.code = proc.wait()
        for t in threads:
            t.join()
    finally:
        for stream in (proc.stdout, proc.stderr):
            stream.close()
        if timer:
            timer.cancel()
    return ran
