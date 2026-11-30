"""Real-socket tests: the server runs as a subprocess with a fake pipeline (SUBGEN_PYTHON = a shell script)."""
import http.client
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import quote

APP = Path(__file__).resolve().parent.parent

FAKE = r"""#!/bin/sh
case "$1" in
  *models.py)
    if [ "$2" = "download" ]; then
      shift; shift
      echo '{"type":"start","id":"'"$1"'","total":100}'
      echo '{"type":"progress","id":"'"$1"'","done":50,"total":100}'
      echo '{"type":"done","id":"'"$1"'"}'
      exit 0
    fi
    if [ -f "$SUBGEN_DATA/models-missing" ]; then echo '{"ready": false, "missing": ["parakeet-ultra"], "models": [{"id":"parakeet-ultra","present":false}]}'
    else echo '{"ready": true, "missing": [], "models": []}'; fi
    exit 0;;
esac
shift
while [ $# -gt 0 ]; do
  case "$1" in --input) IN="$2";; --language) LANG_="$2";; --prime-file) PRIME="$2";; esac
  shift
done
ID=$(basename "$IN"); ID=${ID%%.*}
OUT="$SUBGEN_DATA/runs"; mkdir -p "$OUT"
echo "[hb] $ID consensus_turbo 0s"
printf '# mode=ladder pass=1\n\n1\n00:00:00,000 --> 00:00:01,000\ndraft %s\n\n' "$LANG_" > "$OUT/$ID.ab-engine.$LANG_.srt"
sleep 1
echo "[hb] $ID tiebreak 0s"
printf '# mode=ladder pass=3\n\n1\n00:00:00,000 --> 00:00:01,000\nfinal %s <%s>\n\n' "$LANG_" "$(tr '\n' ' ' < "$PRIME")" > "$OUT/$ID.ab-engine.$LANG_.srt"
echo "[summary] ok=1"
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="subgen_server_test_"))
        cls.data = cls.tmp / "data"
        fake = cls.tmp / "fake-python"
        fake.write_text(FAKE)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        cls.port = free_port()
        env = {**os.environ, "PORT": str(cls.port), "HOST": "127.0.0.1", "SUBGEN_DATA": str(cls.data),
               "SUBGEN_PYTHON": str(fake), "SUBGEN_NO_SUGGEST": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        cls.proc = subprocess.Popen([sys.executable, "-B", str(APP / "server.py")], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                cls.call("GET", "/api/pipeline")
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(timeout=10)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def call(cls, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=15)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        hdrs = dict(headers or {})
        if body is not None:
            hdrs["content-type"] = "application/json"
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        payload = resp.read()
        conn.close()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, payload

    def json(self, method, path, body=None, **kw):
        status, _, payload = self.call(method, path, body, **kw)
        return status, json.loads(payload or b"null")

    def wait_state(self, job_id, predicate, timeout=25):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        conn.request("GET", f"/api/jobs/{job_id}/events")
        resp = conn.getresponse()
        deadline, event, last = time.time() + timeout, None, None
        while time.time() < deadline:
            line = resp.fp.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event == "state":
                last = json.loads(line[6:])
                if predicate(last):
                    conn.close()
                    return last
        conn.close()
        self.fail(f"state never matched; last={last}")

    def upload(self, name="clip.mp3", fetch_only=True, language="fr", prime="", payload=b"ID3" + b"\0" * 2000):
        qs = f"name={quote(name)}&fetchOnly={'1' if fetch_only else '0'}&language={language}&prime={quote(prime)}"
        return self.json("POST", f"/api/uploads?{qs}", raw=payload)


class Routes(ServerCase):
    def test_a_pipeline_and_capabilities(self):
        status, steps = self.json("GET", "/api/pipeline")
        self.assertEqual(status, 200)
        self.assertEqual([s["key"] for s in steps][0], "download")
        status, caps = self.json("GET", "/api/capabilities")
        self.assertEqual(status, 200)
        for key in ("ffmpeg", "ffprobe", "ytdlp", "claude", "afconvert", "suggest"):
            self.assertIsInstance(caps[key], bool, key)
        self.assertFalse(caps["suggest"])  # SUBGEN_NO_SUGGEST=1
        self.assertEqual([x["code"] for x in caps["languages"]], ["fr", "en", "es"])

    def test_b_suggest_is_501_without_the_cli(self):
        status, body = self.json("POST", "/api/suggest", {"mode": "web", "url": "https://example.com/x"})
        self.assertEqual(status, 501)
        self.assertIn("disabled", body["error"])

    def test_c_validation(self):
        self.assertEqual(self.json("POST", "/api/jobs", {"url": ""})[0], 400)
        self.assertEqual(self.json("POST", "/api/jobs", {"url": "https://example.com/v", "language": "xx"})[0], 400)
        self.assertEqual(self.json("POST", "/api/jobs", {"url": "https://example.com/v", "prime": 5})[0], 400)
        self.assertEqual(self.upload(name="notes.txt")[0], 400)
        status, _ = self.json("POST", "/api/uploads?name=clip.mp3", raw=b"")
        self.assertEqual(status, 400)
        self.assertEqual(self.call("GET", "/nope")[0], 404)
        self.assertEqual(self.json("GET", "/api/jobs/missing/srt")[0], 404)

    def test_d_upload_flow_fetch_transcribe_download_retranscribe(self):
        status, body = self.upload(fetch_only=True, language="en")
        self.assertEqual(status, 202, body)
        job = body["id"]
        state = self.wait_state(job, lambda s: s["status"] == "ready")
        self.assertEqual((state["title"], state["source"], state["upload"], state["language"], state["hasMedia"]),
                         ("clip", "upload", True, "en", True))
        self.assertEqual(self.call("GET", f"/api/jobs/{job}/srt")[0], 409)  # nothing yet

        # media: HEAD, full, range
        status, headers, _ = self.call("HEAD", f"/api/jobs/{job}/media")
        self.assertEqual((status, headers["content-type"], headers["accept-ranges"]), (200, "audio/mpeg", "bytes"))
        status, headers, payload = self.call("GET", f"/api/jobs/{job}/media", headers={"Range": "bytes=0-2"})
        self.assertEqual((status, payload, headers["content-range"]), (206, b"ID3", "bytes 0-2/2003"))
        self.assertEqual(self.call("GET", f"/api/jobs/{job}/media", headers={"Range": "bytes=9999-"})[0], 416)

        # transcribe with priming terms: the fake runner echoes them into the final SRT
        status, body = self.json("POST", f"/api/jobs/{job}/transcribe", {"prime": "Zorbak\nMarcelin", "language": "en"})
        self.assertEqual(status, 202, body)
        state = self.wait_state(job, lambda s: s["status"] in ("done", "failed"))
        self.assertEqual(state["status"], "done", state)
        self.assertEqual(state["percent"], 100)
        status, headers, srt = self.call("GET", f"/api/jobs/{job}/srt")
        self.assertEqual(status, 200)
        self.assertIn("final en <Zorbak Marcelin>", srt.decode())
        self.assertNotIn("#", srt.decode())  # header comment stripped
        self.assertIn("clip.en.srt", headers["content-disposition"])
        self.assertEqual(self.call("GET", f"/api/jobs/{job}/txt")[2].decode(), "final en <Zorbak Marcelin>\n")

        # retranscribe (last pass only)
        status, _ = self.json("POST", f"/api/jobs/{job}/retranscribe", {"prime": "Valdoria"})
        self.assertEqual(status, 202)
        self.wait_state(job, lambda s: s["status"] == "done" and s["runs"] == 1)
        self.assertIn("<Valdoria>", self.call("GET", f"/api/jobs/{job}/txt")[2].decode())

        # muxed video: 501 without ffmpeg, otherwise it works or reports an ffmpeg error
        status, _, _ = self.call("GET", f"/api/jobs/{job}/video")
        if shutil.which("ffmpeg"):
            self.assertIn(status, (200, 500))
        else:
            self.assertEqual(status, 501)

        # suggest in transcript mode on an upload job is allowed by validation, but the CLI is disabled here
        status, _ = self.json("POST", "/api/suggest", {"mode": "transcript", "jobId": job})
        self.assertEqual(status, 501)

    def test_e_models_gate_blocks_runs_not_fetches(self):
        flag = self.data / "models-missing"
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("x")
        try:
            status, body = self.upload(fetch_only=False)
            self.assertEqual(status, 409)
            self.assertEqual(body["missing"], ["parakeet-ultra"])
            self.assertIn("Models are missing", body["error"])
            status, body = self.upload(fetch_only=True)  # fetching needs no models
            self.assertEqual(status, 202, body)
            self.wait_state(body["id"], lambda s: s["status"] == "ready")
            status, body2 = self.json("POST", f"/api/jobs/{body['id']}/transcribe", {})
            self.assertEqual(status, 409)
        finally:
            flag.unlink()

    def test_g_models_status_and_download_stream(self):
        status, body = self.json("GET", "/api/models")
        self.assertEqual((status, body["ready"]), (200, True))
        status, _, payload = self.call("POST", "/api/models/download", {"ids": ["parakeet-ultra"]})
        self.assertEqual(status, 200)
        events = [json.loads(x) for x in payload.decode().splitlines()]
        self.assertEqual([e["type"] for e in events], ["start", "progress", "done", "end"])
        self.assertEqual((events[1]["done"], events[1]["total"], events[-1]["ok"]), (50, 100, True))
        self.assertEqual(self.json("POST", "/api/models/download", {"ids": ["../x"]})[0], 400)

    def test_h_models_download_refused_while_a_job_runs(self):
        status, body = self.upload(fetch_only=False)
        self.assertEqual(status, 202, body)
        status, refused = self.json("POST", "/api/models/download", {})
        self.assertEqual(status, 409, refused)
        self.wait_state(body["id"], lambda s: s["status"] == "done")

    def test_zz_second_job_while_busy_is_409(self):
        status, body = self.upload(fetch_only=False)
        self.assertEqual(status, 202, body)
        status, again = self.upload(fetch_only=True)
        self.assertEqual(status, 409, again)
        self.wait_state(body["id"], lambda s: s["status"] == "done")


class Persistence(unittest.TestCase):
    """A finished job survives a server restart: state, transcript and downloads."""

    def start(self, tmp, port):
        fake = tmp / "fake-python"
        env = {**os.environ, "PORT": str(port), "HOST": "127.0.0.1", "SUBGEN_DATA": str(tmp / "data"),
               "SUBGEN_PYTHON": str(fake), "SUBGEN_NO_SUGGEST": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.Popen([sys.executable, "-B", str(APP / "server.py")], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                self.get(port, "/api/pipeline")
                return proc
            except OSError:
                time.sleep(0.1)
        proc.kill()
        raise RuntimeError("server did not start")

    @staticmethod
    def get(port, path, method="GET", raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        conn.request(method, path, body=raw)
        resp = conn.getresponse()
        payload = resp.read()
        conn.close()
        return resp.status, payload

    def settled_state(self, port, job_id, want):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=25)
        conn.request("GET", f"/api/jobs/{job_id}/events")
        resp = conn.getresponse()
        event, deadline = None, time.time() + 25
        while time.time() < deadline:
            line = resp.fp.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event == "state":
                state = json.loads(line[6:])
                if state["status"] == want:
                    conn.close()
                    return state
        conn.close()
        self.fail(f"never reached {want}")

    def test_finished_job_survives_restart(self):
        tmp = Path(tempfile.mkdtemp(prefix="subgen_persist_test_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "fake-python").write_text(FAKE)
        (tmp / "fake-python").chmod(0o755)
        port = free_port()
        proc = self.start(tmp, port)
        try:
            status, body = self.get(port, "/api/uploads?name=clip.mp3&language=en&prime=Zorbak", "POST", b"ID3" + b"\0" * 2000)
            self.assertEqual(status, 202, body)
            job_id = json.loads(body)["id"]
            self.settled_state(port, job_id, "done")
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        port = free_port()
        proc = self.start(tmp, port)
        try:
            state = self.settled_state(port, job_id, "done")
            self.assertTrue(state["canRetranscribe"])
            self.assertEqual(state["language"], "en")
            status, srt = self.get(port, f"/api/jobs/{job_id}/srt")
            self.assertEqual(status, 200)
            self.assertIn(b"final en", srt)
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
