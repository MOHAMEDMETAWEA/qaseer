"""app.py: the render engine choice, the job timeout and the unpacked-zip cap.

These call the route functions directly instead of going through HTTP: the logic under
test is in the handler body, and a real upload would need the whole server.
"""

import asyncio
import io
import time
import zipfile
from pathlib import Path

import pytest

import app as web

BEATS = [{"say": "هوك", "role": "hook", "visual": "v"},
         {"say": "مقطع", "role": "clip", "visual": "v"},
         {"say": "تحليل", "role": "analysis", "visual": "v"},
         {"say": "رأي", "role": "opinion", "visual": "v"}]


def _job(job_id="parent000001", **overrides):
    job = {"id": job_id, "kind": "link", "source": "https://youtu.be/x",
           "url": "https://youtu.be/x", "duration": 60, "status": "done", "step": 6,
           "percent": 100, "error": None, "path": None, "title": "عنوان",
           "voice_engine": "edge", "phase": "script", "created": time.time(),
           "stage_since": time.time()}
    job.update(overrides)
    return job


# ------------------------------------------------------- 4. render voice engine --
def test_render_honours_the_engine_the_ui_sent(monkeypatch):
    """The render job copied voice_engine from the parent job and ignored the payload,
    so the engine the page sent for the render never took effect (the uploaded voice
    files were honoured; the engine choice was not)."""
    monkeypatch.setattr(web, "kick_queue", lambda: None)
    monkeypatch.setitem(web.JOBS, "parent000001", _job(voice_engine="edge"))
    out = asyncio.run(web.api_render({"job_id": "parent000001", "beats": BEATS,
                                      "voice_engine": "habibi"}))
    assert web.JOBS[out["job_id"]]["voice_engine"] == "habibi"


def test_render_keeps_the_parent_engine_when_the_payload_sends_none(monkeypatch):
    monkeypatch.setattr(web, "kick_queue", lambda: None)
    monkeypatch.setitem(web.JOBS, "parent000002", _job("parent000002", voice_engine="habibi"))
    out = asyncio.run(web.api_render({"job_id": "parent000002", "beats": BEATS}))
    assert web.JOBS[out["job_id"]]["voice_engine"] == "habibi"


def test_render_refuses_an_engine_it_does_not_know(monkeypatch):
    monkeypatch.setattr(web, "kick_queue", lambda: None)
    monkeypatch.setitem(web.JOBS, "parent000003", _job("parent000003", voice_engine="habibi"))
    out = asyncio.run(web.api_render({"job_id": "parent000003", "beats": BEATS,
                                      "voice_engine": "elevenlabs"}))
    assert web.JOBS[out["job_id"]]["voice_engine"] == "edge"


# ----------------------------------------------------------- 7. stuck pipeline --
def test_a_hung_pipeline_is_stopped_at_the_time_limit(monkeypatch, tmp_path):
    """Popen was followed by proc.wait() with no timeout, so a stuck job held its queue
    slot for ever. The child here prints one line and then hangs; the run must end well
    before it would have finished on its own."""
    slow = tmp_path / "slow_pipeline.py"
    slow.write_text("import time\nprint('started', flush=True)\ntime.sleep(8)\n",
                    encoding="utf-8")
    monkeypatch.setattr(web, "PIPELINE", slow)
    monkeypatch.setattr(web, "JOB_TIMEOUT", 1)
    monkeypatch.setattr(web, "kick_queue", lambda: None)
    job = _job("hung00000001", status="running", phase="full")
    monkeypatch.setitem(web.JOBS, "hung00000001", job)
    started = time.time()
    web.run_pipeline("hung00000001", "upload", str(tmp_path / "src.mp4"), 30, phase="full")
    elapsed = time.time() - started
    assert elapsed < 6, f"the child was not stopped: run_pipeline took {elapsed:.1f}s"
    assert job["status"] == "error"


def test_wait_child_stops_a_child_that_overruns():
    import subprocess
    import sys

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    started = time.time()
    try:
        assert web._wait_child(proc, 1) is None
        assert time.time() - started < 10
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()


# -------------------------------------------------------------- 8. zip unpack --
class _Upload:
    def __init__(self, data, name="voiceover.zip"):
        self.filename = name
        self._buf = io.BytesIO(data)

    async def read(self, size=-1):
        return self._buf.read(size)


def _zip_with_wav(size):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("line_00.wav", b"\0" * size)
    return buf.getvalue()


def test_a_zip_that_expands_past_the_cap_is_refused(monkeypatch, tmp_path):
    """The 300 MB cap was on the upload only: a zip could still expand to any size."""
    monkeypatch.setattr(web, "VOICEOVER_DIR", tmp_path)
    monkeypatch.setattr(web, "MAX_UNPACK_BYTES", 512 * 1024)
    response = asyncio.run(web.api_voiceover(_Upload(_zip_with_wav(2 * 1024 * 1024))))
    assert getattr(response, "status_code", 200) == 400
    assert not any(tmp_path.iterdir())


def test_a_zip_inside_the_cap_is_still_accepted(monkeypatch, tmp_path):
    monkeypatch.setattr(web, "VOICEOVER_DIR", tmp_path)
    monkeypatch.setattr(web, "MAX_UNPACK_BYTES", 4 * 1024 * 1024)
    response = asyncio.run(web.api_voiceover(_Upload(_zip_with_wav(1024 * 1024))))
    assert isinstance(response, dict)
    assert response["lines"] == 1
