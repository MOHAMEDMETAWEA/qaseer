#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py - the web face of yt2short.

One page, one link, one button: paste a YouTube link, choose the length,
press the button, watch the progress, download the finished vertical short.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Environment:
    YT2SHORT_TEST_MODE=1   UI self-test only: simulates the pipeline and returns
                           a prebuilt video. The page shows a clear "test mode"
                           banner whenever it is on. Never set it in production.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

BASE = Path(__file__).resolve().parent
PIPELINE = BASE / "yt2short.py"
TEST_MODE = os.environ.get("YT2SHORT_TEST_MODE") == "1"
# The public demo runs on a server, not on the visitor's machine, and on some hosts
# YouTube refuses the fetch outright. Both facts are said on the page instead of being
# discovered by the visitor when the button fails.
HOSTED = os.environ.get("YT2SHORT_HOSTED") == "1"
LINK_DISABLED = os.environ.get("YT2SHORT_LINK_DISABLED") == "1"
DEFAULT_SOURCE = "upload" if LINK_DISABLED else os.environ.get("YT2SHORT_DEFAULT_SOURCE", "upload")

# The free OpenAI-compatible model that writes Arabic. Reasoning models spend every
# token thinking and return empty content unless they are told to stop, so the extra
# body fields are set here rather than left to each caller.
if os.environ.get("OPENAI_API_KEY"):
    os.environ.setdefault("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    os.environ.setdefault("OPENAI_MODEL", "nvidia/nemotron-3.5-super-vl:free")
    os.environ.setdefault("YT2SHORT_LLM_EXTRA",
                          '{"reasoning":{"enabled":false},"max_tokens":2000}')
# llm_text prefers a supplied Groq, Gemini, or OpenAI-compatible key. Without one,
# it uses the project's keyless public writing fallback rather than silently turning
# the promised Iraqi script into a transcript montage.
os.environ.setdefault("YT2SHORT_SCRIPT_MODE", "llm")
# ---------------------------------------------------------------- voices ---
# edge-tts is the default and needs nothing installed. The cloned backend is
# optional: when its packages or its reference clip are missing the page says so
# and the pipeline falls back to edge-tts instead of failing the job.
def _voice_backends():
    """What can this machine actually do? Checked without importing torch: the
    web process must not carry a 500 MB import just to draw a button."""
    import importlib.util
    reasons = []
    for mod in ("torch", "soundfile", "f5_tts", "habibi_tts"):
        try:
            if importlib.util.find_spec(mod) is None:
                reasons.append(f"{mod} مش مسطّب")
        except Exception:
            reasons.append(f"{mod} مش مسطّب")
    own = Path(os.environ.get("YT2SHORT_HABIBI_REF") or (BASE / "voice" / "ref.wav"))
    example = BASE / "voice" / "ref_example.wav"
    ref = own if own.is_file() else example
    is_example = not own.is_file()
    ref_env = os.environ.get("YT2SHORT_HABIBI_REF_TEXT")
    ref_txt = (Path(ref_env) if (ref_env and Path(ref_env).is_file())
               else (BASE / "voice" / ("ref.txt" if not is_example else "ref_example.txt")))
    if not ref.is_file():
        reasons.append("مفيش تسجيل مرجع في voice/ref.wav")
    has_text = bool(ref_env and not Path(ref_env).is_file()) or (
        ref_txt.is_file() and bool(ref_txt.read_text(encoding="utf-8").strip()))
    if not has_text:
        reasons.append("مفيش نص للمرجع في voice/ref.txt")
    return {"habibi": {"ok": not reasons, "reason": "; ".join(reasons), "ref": ref.name,
                       "example": is_example}}


VOICES = _voice_backends()
HABIBI = VOICES["habibi"]

VOICEOVER_DIR = Path(os.environ.get("YT2SHORT_VOICEOVER_DIR") or (BASE / "voiceovers"))
MAX_CONCURRENT = int(os.environ.get("YT2SHORT_MAX_JOBS", "2"))
# A pipeline child that never returns would hold one of those slots for ever.
JOB_TIMEOUT = int(os.environ.get("YT2SHORT_JOB_TIMEOUT", "7200"))
# The upload cap is 300 MB; a zip can still expand to gigabytes, so the unpacked bytes
# get their own cap (the Colab wavs are already compressed, so 2x the upload is roomy).
MAX_UNPACK_BYTES = int(os.environ.get("YT2SHORT_MAX_UNPACK_BYTES", str(600 * 1024 * 1024)))
JOB_TTL = 3 * 3600

app = FastAPI(title="yt2short")

JOBS = {}
LOCK = threading.Lock()
RUNNING = {"count": 0}

STEPS = [
    "تحليل الفيديو",
    "كتابة السكربت",
    "تسجيل الصوت",
    "تجهيز المشاهد",
    "الترجمة",
    "التجميع",
]

# where each pipeline log line lands in the step list, and the percent floor
STAGE_MARKERS = [
    ("pulling transcript", 0, 4),
    ("transcript loaded", 0, 4),
    ("writing the arabic script", 1, 18),
    ("reusing the script", 1, 18),
    ("synthesising the voice", 2, 38),
    ("narration:", 3, 58),
    ("preparing the scene images", 3, 58),
    ("downloading the source video", 3, 58),
    ("captions:", 4, 80),
    ("assembling", 5, 88),
]

FRIENDLY_ERRORS = [
    (r"extractive script needs at least five",
     "الفيديو ده فيه كلام قليل أوي: محتاج خمس جمل على الأقل عشان أطلع منه شورت. جرّب فيديو أطول شوية."),
    (r"429|too many requests", "يوتيوب رفض تحميل الفيديو من السيرفر دلوقتي. جرّب تاني بعد شوية أو استخدم فيديو تاني."),
    (r"sign in to confirm|bot", "يوتيوب طلب تحقق بشري للفيديو ده. جرّب فيديو تاني."),
    (r"private|unavailable|not available", "الفيديو ده مش متاح للتحميل. اتأكد إنه عام وشغّال."),
    (r"no subtitle|no captions|could not hear enough speech", "الفيديو ده مفيهوش كلام مفهوم (نصوص) أقدر أشتغل عليه."),
    (r"could not get a usable script", "مقدرتش أكتب سكربت من الفيديو ده. جرّب فيديو فيه كلام أوضح."),
    (r"image|scene", "مقدرتش أجهّز مشاهد الفيديو. جرّب تاني."),
    (r"ffmpeg", "حصلت مشكلة في تركيب الفيديو. جرّب تاني."),
    (r"does not meet the brief",
     "السكربت اللي طلع ما استوفاش شروط الهيكل (هوك + لقطة + تحليل + رأي). جرّب تاني أو عدّل السكربت."),
    (r"script provider rejected",
     "خدمة كتابة السكربت رفضت الطلب دلوقتي، والشورت ما اتعملش. جرّب تاني أو ضيف مفتاح API في config.bat."),
    (r"script provider unavailable|free limit|rate limit",
     "الخدمة المجانية لكتابة السكربت مشغولة حالياً (تقبل طلباً كل 45 ثانية). استنى دقيقة وجرّب تاني، أو ضيف مفتاح API في config.bat."),
    (r"invalid model",
     "موديل كتابة السكربت غير متاح حالياً عند المزوّد. حدّث الأداة أو غيّر الموديل في config.bat."),
    (r"edge-tts failed",
     "مشكلة في توليد الصوت على السيرفر. الشورت ما اتعملش. جرّب تاني، ولو اتكررت قولنا."),
    (r"renders source footage only",
     "النسخة دي بتقطع من فيديو حقيقي بس، مش بتولّد صور. حط لينك فيديو فيه متكلم."),
    (r"the voice file for beat",
     "الصوت طلع فاضي في مشهد من المشاهد، فالشورت ما اتعملش. جرّب تاني."),
    (r"no usable stretch",
     "الفيديو ده مش مناسب: لقيت {found} ثانية بس لقطات ثابتة والوش للكاميرا، "
     "ومحتاج {need} ثانية على الأقل. جرّب فيديو الكاميرا فيه ثابتة على المتكلم."),
]


def friendly(text):
    raw = text or ""
    tb = re.split(r"Traceback \(most recent call last\):", raw)[-1]
    for candidate in (tb, raw):
        low = candidate.lower()
        m = re.search(r"(?:only|has) ([\d.]+)s of continuous frontal footage(?:, needs| and needs) at least ([\d.]+)s", candidate)
        if m and ("no usable stretch" in low or "frontal footage" in low):
            return ("الفيديو ده مش مناسب: لقيت "
                    f"{float(m.group(1)):.0f} ثانية بس لقطات ثابتة والوش للكاميرا، "
                    f"ومحتاج {float(m.group(2)):.0f} ثانية على الأقل (مشهدين). "
                    "جرّب فيديو الكاميرا فيه ثابتة على المتكلم.")
        for pat, msg in FRIENDLY_ERRORS:
            if re.search(pat, low):
                return msg
    return "حصلت مشكلة وأنا بصنع الشورت. جرّب تاني، ولو اتكررت جرّب فيديو تاني."


def valid_url(u):
    u = (u or "").strip()
    if not re.match(r"^https?://", u):
        u = "https://" + u
    host = re.sub(r"^https?://", "", u).split("/")[0].lower()
    ok = host in {
        "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
        "youtu.be", "www.youtu.be",
    } or host.endswith(".youtube.com")
    return (u, ok)


def _voiceover_path(voice_id):
    """A voice_id from /api/voiceover -> the folder the pipeline reads line_*.wav from."""
    vid = str(voice_id or "").strip()
    if not vid or not re.match(r"^[0-9a-f]{12}$", vid):
        return None
    d = VOICEOVER_DIR / vid
    return str(d) if d.is_dir() and list(d.glob("line_*.wav")) else None


def _engine_of(payload):
    e = str((payload or {}).get("voice_engine") or "edge").strip().lower()
    return e if e in ("edge", "habibi") else "edge"


def workdir_for(job_id):
    d = Path(tempfile.gettempdir()) / "yt2short_jobs" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _kill_child(proc, flag=None):
    """Stop a pipeline child that ran past JOB_TIMEOUT."""
    if flag is not None:
        flag.set()
    try:
        proc.kill()
    except Exception:
        pass


def _wait_child(proc, timeout):
    """Wait for a child, but never without a limit."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_child(proc)
        try:
            proc.wait(timeout=30)
        except Exception:
            pass
        return None


def set_stage(job, idx, percent):
    job["step"] = idx
    job["percent"] = max(job["percent"], percent)
    job["stage_since"] = time.time()


def run_pipeline(job_id, kind, source, duration, phase="full", script_path=None):
    job = JOBS[job_id]
    wd = workdir_for(job_id)
    out = wd / "short.mp4"
    job["status"] = "running"
    set_stage(job, 0, 3)

    if TEST_MODE:
        demo = BASE / "out" / "demo7.mp4"
        for i, pct in [(0, 10), (1, 30), (2, 50), (3, 68), (4, 82), (5, 92)]:
            set_stage(job, i, pct)
            time.sleep(3)
        shutil.copyfile(demo, out)
        job["percent"] = 100
        job["status"] = "done"
        job["path"] = str(out)
        job["title"] = "نموذج تجريبي"
        return

    common = [
        "--duration", str(duration),
        "--source-clips",
        "--framing", "facecrop",
        "--workdir", str(wd),
        "-o", str(out),
    ]
    if os.environ.get("YT2SHORT_SCRIPT_MODE", "llm").lower() == "extractive":
        common += ["--extractive"]
    vd = (job.get("voice_dir") or os.environ.get("YT2SHORT_VOICE_DIR", "")).strip()
    if vd and Path(vd).is_dir() and list(Path(vd).glob("line_*.wav")):
        # pre-rendered lines: from the Colab notebook, or a folder the owner prepared
        common += ["--voice-dir", vd]
        job["voice"] = "صوت جاهز (كولاب)"
    else:
        engine = (job.get("voice_engine")
                  or os.environ.get("YT2SHORT_VOICE_ENGINE") or "edge").lower()
        if engine == "habibi":
            # the cloned voice; yt2short falls back to edge-tts by itself if it cannot run
            common += ["--voice-engine", "habibi"]
            job["voice"] = "صوت بلال (مقلَّد)"
        else:
            # Iraqi Arabic neural voice by default: the dialect the client asked for.
            # Override with YT2SHORT_VOICE (any edge-tts name, or 'gtts').
            common += ["--voice", os.environ.get("YT2SHORT_VOICE", "ar-IQ-BasselNeural")]
            job["voice"] = os.environ.get("YT2SHORT_VOICE", "ar-IQ-BasselNeural")
    if kind == "upload":
        cmd = [sys.executable, str(PIPELINE), "--file", source] + common
    else:
        cmd = [sys.executable, str(PIPELINE), source] + common
    if phase == "script":
        cmd += ["--script-only"]
    if script_path:
        cmd += ["--script-file", str(script_path)]
    log_path = wd / "pipeline.log"
    tail = []
    timed_out = threading.Event()
    try:
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", cwd=str(BASE),
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            )
            # The watchdog covers the read loop as well as the wait: a child that stops
            # printing blocks this loop with no timeout at all, so a wait-only limit
            # would still leave a stuck job holding its queue slot for ever.
            timer = threading.Timer(JOB_TIMEOUT, _kill_child, args=(proc, timed_out))
            timer.daemon = True
            timer.start()
            try:
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    tail.append(line.rstrip())
                    tail[:] = tail[-60:]
                    low = line.lower()
                    for marker, idx, pct in STAGE_MARKERS:
                        if marker in low:
                            set_stage(job, idx, pct)
                            break
            finally:
                timer.cancel()
            code = _wait_child(proc, 60)
        if timed_out.is_set():
            job["status"] = "error"
            job["error"] = friendly("the job passed its time limit and was stopped")
            return
        if phase == "script":
            sf = wd / "script.json"
            if code != 0 or not sf.exists():
                job["status"] = "error"
                job["error"] = friendly("\n".join(tail))
                return
            try:
                data = json.loads(sf.read_text(encoding="utf-8"))
                beats = data.get("beats") or []
                if not beats:
                    job["status"] = "error"
                    job["error"] = friendly("could not get a usable script")
                    return
                job["script"] = beats
                job["script_mode"] = data.get("script_mode") or "llm"
                job["title"] = data.get("title") or "الشورت بتاعك"
                job["words"] = sum(len((b.get("say") or "").split()) for b in beats)
                job["percent"] = 100
                job["status"] = "done"
            except Exception:
                job["status"] = "error"
                job["error"] = friendly("could not get a usable script")
            return
        if code != 0 or not out.exists():
            job["status"] = "error"
            job["error"] = friendly("\n".join(tail))
            return
        job["percent"] = 100
        job["status"] = "done"
        job["path"] = str(out)
        job["title"] = title_of(wd)
    except Exception:
        job["status"] = "error"
        job["error"] = friendly("")
    finally:
        with LOCK:
            RUNNING["count"] = max(0, RUNNING["count"] - 1)
        kick_queue()


def title_of(wd):
    try:
        data = json.loads((wd / "script.json").read_text(encoding="utf-8"))
        return data.get("title") or "الشورت بتاعك"
    except Exception:
        return "الشورت بتاعك"


def kick_queue():
    with LOCK:
        for jid, job in JOBS.items():
            if job["status"] == "queued" and RUNNING["count"] < MAX_CONCURRENT:
                RUNNING["count"] += 1
                job["status"] = "starting"
                t = threading.Thread(
                    target=run_pipeline,
                    args=(jid, job["kind"], job["source"], job["duration"],
                          job.get("phase", "full"), job.get("script_path")),
                    daemon=True,
                )
                t.start()


def cleanup_loop():
    while True:
        time.sleep(600)
        now = time.time()
        with LOCK:
            for jid in [j for j, job in JOBS.items() if now - job["created"] > JOB_TTL]:
                shutil.rmtree(workdir_for(jid), ignore_errors=True)
                JOBS.pop(jid, None)


threading.Thread(target=cleanup_loop, daemon=True).start()


@app.post("/api/start")
async def api_start(payload: dict):
    raw = (payload.get("url") or "").strip()
    url, ok = valid_url(raw)
    if not raw:
        return JSONResponse({"error": "حط لينك الفيديو الأول."}, status_code=400)
    if not ok:
        return JSONResponse({"error": "ده مش لينك يوتيوب. حط لينك فيديو من يوتيوب."}, status_code=400)
    try:
        duration = int(payload.get("duration") or 60)
    except Exception:
        duration = 60
    duration = max(30, min(90, duration))

    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {
            "id": job_id, "kind": "link", "source": url, "url": url,
            "duration": duration, "status": "queued",
            "voice_engine": _engine_of(payload),
            "step": 0, "percent": 1, "error": None, "path": None, "title": None,
            "created": time.time(), "stage_since": time.time(),
        }
    kick_queue()
    return {"job_id": job_id}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), duration: int = Form(60),
                     voice_engine: str = Form("edge")):
    name = (file.filename or "source.mp4").lower()
    if not name.endswith((".mp4", ".mov", ".m4v", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".aac", ".ogg")):
        return JSONResponse({"error": "ارفع فيديو أو صوت (mp4 أو mov أو mp3 ...)."}, status_code=400)
    job_id = uuid.uuid4().hex[:12]
    wd = workdir_for(job_id)
    target = wd / ("source" + Path(name).suffix)
    size = 0
    with open(target, "wb") as fh:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 500 * 1024 * 1024:
                fh.close()
                shutil.rmtree(wd, ignore_errors=True)
                return JSONResponse({"error": "الملف كبير أوي (الحد 500 ميجا)."}, status_code=400)
            fh.write(chunk)
    if size < 20000:
        shutil.rmtree(wd, ignore_errors=True)
        return JSONResponse({"error": "الملف فاضي أو تالف. جرّب ملف تاني."}, status_code=400)
    duration = max(30, min(90, int(duration or 60)))
    with LOCK:
        JOBS[job_id] = {
            "id": job_id, "kind": "upload", "source": str(target), "url": None,
            "duration": duration, "status": "queued", "step": 0, "percent": 1,
            "voice_engine": (voice_engine or "edge"),
            "error": None, "path": None, "title": None,
            "created": time.time(), "stage_since": time.time(),
        }
    kick_queue()
    return {"job_id": job_id}


@app.post("/api/script-upload")
async def api_script_upload(file: UploadFile = File(...), duration: int = Form(60),
                            voice_engine: str = Form("edge")):
    """Step one for a local file: transcribe + write the script, and stop for approval."""
    name = (file.filename or "source.mp4").lower()
    if not name.endswith((".mp4", ".mov", ".m4v", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".aac", ".ogg")):
        return JSONResponse({"error": "ارفع فيديو أو صوت (mp4 أو mov أو mp3 ...)."}, status_code=400)
    job_id = uuid.uuid4().hex[:12]
    wd = workdir_for(job_id)
    target = wd / ("source" + Path(name).suffix)
    size = 0
    with open(target, "wb") as fh:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 500 * 1024 * 1024:
                fh.close()
                shutil.rmtree(wd, ignore_errors=True)
                return JSONResponse({"error": "الملف كبير أوي (الحد 500 ميجا)."}, status_code=400)
            fh.write(chunk)
    if size < 20000:
        shutil.rmtree(wd, ignore_errors=True)
        return JSONResponse({"error": "الملف فاضي أو تالف. جرّب ملف تاني."}, status_code=400)
    duration = max(30, min(90, int(duration or 60)))
    with LOCK:
        JOBS[job_id] = {
            "id": job_id, "kind": "upload", "source": str(target), "url": None,
            "duration": duration, "status": "queued", "step": 0, "percent": 1,
            "voice_engine": (voice_engine or "edge"),
            "error": None, "path": None, "title": None, "phase": "script",
            "created": time.time(), "stage_since": time.time(),
        }
    kick_queue()
    return {"job_id": job_id}


@app.post("/api/script")
async def api_script(payload: dict):
    """Step one: ingest + write the script, and stop for approval."""
    raw = (payload.get("url") or "").strip()
    url, ok = valid_url(raw)
    if not raw or not ok:
        return JSONResponse({"error": "حط لينك يوتيوب صحيح."}, status_code=400)
    try:
        duration = max(30, min(90, int(payload.get("duration") or 60)))
    except Exception:
        duration = 60
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {
            "id": job_id, "kind": "link", "source": url, "url": url, "duration": duration,
            "status": "queued", "step": 0, "percent": 1, "error": None, "path": None,
            "voice_engine": _engine_of(payload),
            "title": None, "phase": "script", "created": time.time(), "stage_since": time.time(),
        }
    kick_queue()
    return {"job_id": job_id}


@app.post("/api/render")
async def api_render(payload: dict):
    """Step two: render from the script the user approved (or edited)."""
    job_id = (payload.get("job_id") or "").strip()
    beats = payload.get("beats")
    parent = JOBS.get(job_id)
    if not parent:
        return JSONResponse({"error": "الشغل ده مش موجود."}, status_code=404)
    if not isinstance(beats, list) or len(beats) < 3:
        return JSONResponse({"error": "السكربت فاضي أو ناقص."}, status_code=400)
    raw_beats = []
    for b in beats:
        say = (b.get("say") or "").strip()
        if not say:
            continue
        raw_beats.append((say, (b.get("role") or "").strip().lower(),
                          (b.get("visual") or "a person talking to camera").strip()))
    if len(raw_beats) < 3:
        return JSONResponse({"error": "السكربت فاضي أو ناقص."}, status_code=400)
    clean = []
    valid_roles = {"hook", "clip", "analysis", "opinion"}
    n = len(raw_beats)
    for i, (say, role, visual) in enumerate(raw_beats):
        if role not in valid_roles or (i == 0 and role != "hook") or (i == 1 and role != "clip") or (i == n - 1 and role != "opinion") or (0 < i < n - 1 and i != 1 and role != "analysis"):
            role = "hook" if i == 0 else ("clip" if i == 1 else ("opinion" if i == n - 1 else "analysis"))
        clean.append({"say": say, "role": role, "visual": visual})
    new_id = uuid.uuid4().hex[:12]
    wd = workdir_for(new_id)
    script_path = wd / "script_approved.json"
    script_path.write_text(json.dumps({"title": parent.get("title") or "الشورت بتاعك",
                                       "beats": clean}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    with LOCK:
        JOBS[new_id] = {
            "id": new_id, "kind": parent["kind"], "source": parent["source"],
            "url": parent.get("url"), "duration": parent["duration"], "status": "queued",
            "step": 0, "percent": 1, "error": None, "path": None,
            "voice_engine": (_engine_of(payload) if (payload or {}).get("voice_engine")
                             else (parent.get("voice_engine") or "edge")),
            "voice_dir": _voiceover_path(payload.get("voice_dir")),
            "title": parent.get("title"), "phase": "full", "script_path": str(script_path),
            "created": time.time(), "stage_since": time.time(),
        }
    kick_queue()
    return {"job_id": new_id}


@app.get("/api/status/{job_id}")
async def api_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "الشغل ده مش موجود."}, status_code=404)
    percent = job["percent"]
    if job["status"] in ("running", "starting") and percent < 96:
        # creep inside a long step so the bar keeps moving
        creep = min(6.0, (time.time() - job["stage_since"]) / 25.0)
        percent = min(96, percent + creep)
    out = {
        "status": job["status"],
        "step": job["step"],
        "percent": round(percent),
        "error": job["error"],
        "title": job["title"],
        "voice": job.get("voice"),
        "steps": STEPS,
    }
    try:
        vp = workdir_for(job_id) / "voice_progress.json"
        if vp.is_file():
            out["voice_progress"] = json.loads(vp.read_text(encoding="utf-8"))
    except Exception:
        pass
    if job["status"] == "done" and job.get("phase") == "script":
        out["script"] = job.get("script") or []
        out["script_mode"] = job.get("script_mode") or "llm"
    if job["status"] == "done" and job.get("path"):
        out["download"] = f"/api/download/{job_id}"
        out["size_mb"] = round(Path(job["path"]).stat().st_size / 1e6, 1)
    return out


@app.get("/api/script-text/{job_id}")
async def api_script_text(job_id: str):
    """The approved script as one line per beat - the input the Colab voice notebook
    expects. Plain text so it can be downloaded and uploaded as-is."""
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "الشغل ده مش موجود."}, status_code=404)
    beats = job.get("script") or []
    if not beats:
        return JSONResponse({"error": "مفيش سكربت جاهز للشغل ده."}, status_code=404)
    text = "\n".join((b.get("say") or "").strip() for b in beats if (b.get("say") or "").strip())
    return Response(content=text + "\n", media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="script.txt"'})


@app.post("/api/voiceover")
async def api_voiceover(file: UploadFile = File(...)):
    """A zip of line_00.wav ... from the Colab notebook (or a folder the owner made).

    Nothing is generated here: the app only checks the lines exist, in order, and
    hands the folder to the pipeline as --voice-dir.
    """
    name = (file.filename or "voiceover.zip").lower()
    if not name.endswith(".zip"):
        return JSONResponse({"error": "ارفع ملف zip فيه line_00.wav و line_01.wav ..."}, status_code=400)
    vid = uuid.uuid4().hex[:12]
    d = VOICEOVER_DIR / vid
    d.mkdir(parents=True, exist_ok=True)
    zpath = d / "upload.zip"
    size = 0
    with open(zpath, "wb") as fh:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 300 * 1024 * 1024:
                fh.close()
                shutil.rmtree(d, ignore_errors=True)
                return JSONResponse({"error": "الملف كبير أوي (الحد 300 ميجا)."}, status_code=400)
            fh.write(chunk)
    too_big = False
    try:
        import zipfile
        with zipfile.ZipFile(zpath) as z:
            written = 0
            for info in z.infolist():
                m = info.filename
                base = Path(m).name
                if not base.lower().endswith(".wav"):
                    continue
                if base.startswith(".") or "/.." in m:
                    continue
                # The cap above is on the upload. The declared member size is checked
                # before anything is written, and the bytes actually written are counted
                # as well, because the declared size is a claim from the archive.
                if written + max(0, int(info.file_size or 0)) > MAX_UNPACK_BYTES:
                    too_big = True
                    break
                with z.open(m) as src, open(d / base, "wb") as out:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        written += len(buf)
                        if written > MAX_UNPACK_BYTES:
                            too_big = True
                            break
                        out.write(buf)
                if too_big:
                    break
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        return JSONResponse({"error": f"مقدرتش أفتح الـzip ({type(e).__name__})."}, status_code=400)
    finally:
        zpath.unlink(missing_ok=True)
    if too_big:
        shutil.rmtree(d, ignore_errors=True)
        return JSONResponse({"error": "الصوت لما ينفك أكبر من الحد المسموح. ارفع ملف أصغر."},
                            status_code=400)
    lines = sorted(d.glob("line_*.wav"))
    if not lines:
        shutil.rmtree(d, ignore_errors=True)
        return JSONResponse({"error": "مفيش line_00.wav جوه الـzip. الملف لازم يطلع من نوتبوك كولاب زي ما هو."},
                            status_code=400)
    total = 0.0
    for p in lines:
        try:
            total += float(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                           "format=duration", "-of", "csv=p=0", str(p)],
                                          capture_output=True, text=True).stdout.strip() or 0)
        except Exception:
            pass
    return {"voice_id": vid, "lines": len(lines), "seconds": round(total, 1),
            "dir": str(d)}


@app.get("/api/download/{job_id}")
async def api_download(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or not job.get("path"):
        return JSONResponse({"error": "الملف مش جاهز."}, status_code=404)
    name = "short.mp4"
    return FileResponse(job["path"], media_type="video/mp4", filename=name)


@app.get("/api/voice")
async def api_voice():
    """What the page needs to say the truth about the wait.

    No torch import here: the device is read from what the last run recorded, plus a
    cheap nvidia-smi probe for the case where no run has happened yet.
    """
    out = {"habibi_ok": bool(HABIBI.get("ok")), "reason": HABIBI.get("reason") or "",
           "ref": HABIBI.get("ref"), "example": bool(HABIBI.get("example")),
           "rtf": None, "device": None, "device_name": None, "gpu_hint": None}
    try:
        gpu = shutil.which("nvidia-smi")
        if gpu:
            r = subprocess.run([gpu, "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                out["gpu_hint"] = r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    try:
        import voice_habibi as vh
        rtf, data = vh.measured_rtf()
        if data:
            out["device"] = data.get("device")
            out["device_name"] = data.get("device_name")
        if rtf:
            out["rtf"] = round(rtf, 1)
            out["rtf_source"] = "measured"
    except Exception:
        pass
    if out["device"] is None:
        out["device"] = "cuda" if out["gpu_hint"] else "cpu"
    if out["rtf"] is None:
        out["rtf"] = 3.0 if out["device"] == "cuda" else None
        out["rtf_source"] = "expected"
    return out


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(PAGE)


PAGE = r"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>قصير — من فيديو طويل لشورت جاهز</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0b0b12; --card:#14141f; --card2:#1b1b29; --line:#262636;
    --ink:#f4f4f8; --dim:#9a9ab0; --brand:#7c5cff; --brand2:#ff5c8a;
    --ok:#31d0aa; --err:#ff5f6d;
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0}
  body{
    background:
      radial-gradient(900px 600px at 85% -10%, rgba(124,92,255,.28), transparent 60%),
      radial-gradient(700px 500px at 10% 110%, rgba(255,92,138,.20), transparent 60%),
      var(--bg);
    color:var(--ink); font-family:'Cairo',system-ui,-apple-system,'Segoe UI',Tahoma,sans-serif;
    min-height:100vh; display:flex; flex-direction:column; align-items:center;
    padding:28px 18px 48px;
  }
  .wrap{width:100%; max-width:620px}
  header{display:flex; align-items:center; gap:12px; margin-bottom:26px}
  .mark{
    width:44px;height:44px;border-radius:14px;
    background:linear-gradient(135deg,var(--brand),var(--brand2));
    display:grid;place-items:center;font-weight:800;font-size:20px;color:#fff;
    box-shadow:0 10px 30px rgba(124,92,255,.35);
  }
  .brand{font-weight:800;font-size:20px;letter-spacing:-.2px}
  .brand small{display:block;font-weight:400;font-size:13px;color:var(--dim);letter-spacing:0}
  h1{font-size:30px;line-height:1.35;margin:6px 0 8px;font-weight:800;letter-spacing:-.4px}
  h1 span{background:linear-gradient(135deg,#a58bff,#ff86a6);-webkit-background-clip:text;background-clip:text;color:transparent}
  .sub{color:var(--dim);font-size:15px;margin:0 0 22px;line-height:1.8}
  .card{background:linear-gradient(180deg,var(--card),var(--card2));border:1px solid var(--line);
        border-radius:22px;padding:22px;box-shadow:0 24px 60px rgba(0,0,0,.45)}
  label{display:block;font-size:13px;color:var(--dim);margin:0 0 8px}
  input[type=url]{
    width:100%;padding:15px 16px;border-radius:14px;border:1px solid var(--line);
    background:#0e0e17;color:var(--ink);font-family:inherit;font-size:15px;outline:none;
    direction:ltr;text-align:left;
  }
  input[type=url]:focus{border-color:var(--brand);box-shadow:0 0 0 3px rgba(124,92,255,.18)}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:18px}
  .seg{display:flex;background:#0e0e17;border:1px solid var(--line);border-radius:14px;padding:4px}
  .seg button{
    flex:1;border:0;background:transparent;color:var(--dim);font-family:inherit;
    font-size:14px;font-weight:600;padding:10px 6px;border-radius:10px;cursor:pointer;
  }
  .seg button.on{background:#242438;color:#fff;box-shadow:0 2px 10px rgba(0,0,0,.35)}
  .seg button:disabled{opacity:.4;cursor:not-allowed}
  .go{
    width:100%;margin-top:20px;padding:16px;border:0;border-radius:16px;cursor:pointer;
    background:linear-gradient(135deg,var(--brand),var(--brand2));color:#fff;
    font-family:inherit;font-size:17px;font-weight:800;letter-spacing:-.2px;
    box-shadow:0 16px 36px rgba(124,92,255,.35); transition:transform .12s ease, opacity .2s;
  }
  .go:hover{transform:translateY(-1px)}
  .go:disabled{opacity:.55;cursor:progress;transform:none}
  .hint{color:var(--dim);font-size:12.5px;margin-top:12px;text-align:center}
  .panel{margin-top:20px;display:none}
  .panel.show{display:block}
  .bar{height:10px;background:#0e0e17;border-radius:99px;overflow:hidden;border:1px solid var(--line)}
  .bar i{display:block;height:100%;width:2%;border-radius:99px;
         background:linear-gradient(90deg,var(--brand),var(--brand2));transition:width .5s ease}
  .pct{display:flex;justify-content:space-between;align-items:center;margin:0 0 10px;font-size:13.5px;color:var(--dim)}
  .pct b{color:var(--ink);font-weight:700}
  ol.steps{list-style:none;margin:16px 0 0;padding:0;display:grid;gap:10px}
  ol.steps li{display:flex;align-items:center;gap:10px;font-size:14px;color:var(--dim)}
  ol.steps li .dot{width:18px;height:18px;border-radius:50%;border:2px solid #33334a;display:grid;place-items:center;font-size:11px}
  ol.steps li.done{color:var(--ink)}
  ol.steps li.done .dot{background:var(--ok);border-color:var(--ok);color:#05221b}
  ol.steps li.now{color:#fff;font-weight:700}
  ol.steps li.now .dot{border-color:var(--brand);box-shadow:0 0 0 4px rgba(124,92,255,.18)}
  .err{display:none;margin-top:18px;background:rgba(255,95,109,.10);border:1px solid rgba(255,95,109,.35);
       color:#ffd7da;border-radius:14px;padding:14px 16px;font-size:14px;line-height:1.8}
  .err.show{display:block}
  .err button{margin-top:10px;background:#2a1a22;color:#ffd7da;border:1px solid rgba(255,95,109,.4);
              border-radius:10px;padding:8px 14px;font-family:inherit;font-size:13px;cursor:pointer}
  textarea#scriptedit{width:100%;min-height:210px;margin-top:6px;padding:14px;border-radius:14px;
    border:1px solid var(--line);background:#0e0e17;color:var(--ink);font-family:inherit;
    font-size:15px;line-height:2;resize:vertical;direction:rtl}
  .done{display:none;margin-top:18px;text-align:center}
  .done.show{display:block}
  video{width:100%;max-height:460px;border-radius:16px;background:#000;border:1px solid var(--line)}
  .dl{display:inline-block;margin-top:14px;padding:14px 26px;border-radius:14px;text-decoration:none;
      background:linear-gradient(135deg,var(--ok),#22a98a);color:#04231c;font-weight:800;font-size:15px}
  footer{margin-top:28px;color:#5f5f78;font-size:12px;text-align:center;line-height:1.9}
  .testbar{width:100%;max-width:620px;margin-bottom:14px;background:rgba(255,193,7,.12);
           border:1px solid rgba(255,193,7,.35);color:#ffe08a;border-radius:12px;padding:10px 14px;font-size:13px}
</style>
</head>
<body>
<div class="wrap">
  __TESTBAR__
  __LINKBAR__
  <header>
    <div class="mark">ق</div>
    <div class="brand">قصير<small>من فيديو طويل لشورت جاهز للنشر</small></div>
  </header>

  <h1>حط لينك الفيديو، وخد <span>شورت جاهز</span> في دقايق</h1>
  <p class="sub">بنقرا الفيديو، وبنكتب منه سكربت عراقي قصير ومشوق، بنسجّل صوت عراقي، وبنقطّع المشاهد ونحط الترجمة. الناتج فيديو رأسي ٩:١٦ من ٣٠ ثانية لـ ٩٠ ثانية، جاهز تنزّله وتنشره.</p>

  <div class="card">
    <div id="urlbox" style="display:none">
    <label for="url">لينك فيديو يوتيوب</label>
    <input id="url" type="url" placeholder="https://www.youtube.com/watch?v=..." autocomplete="off" spellcheck="false">
    </div>

    <div class="row">
      <div>
        <label>المصدر</label>
        <div class="seg" id="src">
          <button type="button" data-v="upload">ارفع الفيديو</button>
          <button type="button" data-v="link" __LINKATTR__>لينك يوتيوب</button>
        </div>
      </div>
      <div>
        <label>طول الشورت</label>
        <div class="seg" id="len">
          <button type="button" data-v="30">٣٠ ثانية</button>
          <button type="button" class="on" data-v="60">٦٠ ثانية</button>
          <button type="button" data-v="90">٩٠ ثانية</button>
        </div>
      </div>
    </div>
    <div style="margin-top:16px">
      <label>الصوت</label>
      <div class="seg" id="vce">
        <button type="button" class="on" data-v="edge">صوت عراقي جاهز (سريع)</button>
        <button type="button" data-v="habibi" __HABIBIATTR__>صوت بلال المقلَّد</button>
        <button type="button" data-v="voiceover">صوت جاهز (كولاب)</button>
      </div>
      <div class="hint" id="vcnote" style="margin-top:8px"></div>
    </div>

    <div id="filebox" style="margin-top:16px">
      <label for="file">ملف الفيديو من جهازك</label>
      <input id="file" type="file" accept="video/*,audio/*">
      <div class="hint" id="fname" style="margin-top:8px"></div>
    </div>
    <div class="hint" id="srcnote">__UPLOADNOTE__</div>

    <button class="go" id="go">اصنع الشورت</button>
    <div class="hint">من غير تسجيل ولا اشتراك. الفيديو لازم يكون فيه كلام مفهوم.</div>

    <div class="err" id="err"><span id="errmsg"></span><br><button id="retry">جرّب تاني</button></div>

    <div class="panel" id="panel">
      <div class="pct"><b id="stage">بنجهّز الشغل…</b><span id="pctnum">0%</span></div>
      <div class="bar"><i id="fill"></i></div>
      <div class="hint" id="waitnote" style="display:none;text-align:right;margin-top:8px"></div>
      <ol class="steps" id="steps"></ol>
    </div>

    <div class="panel" id="scriptbox">
      <div class="pct"><b>راجع السكربت قبل ما نعمل الفيديو</b><span id="wordcount"></span></div>
      <div class="hint" style="text-align:right;margin:0 0 8px">السطر ١: الخطاف (أول ٣ ثوانٍ) • السطر ٢: سياق اللقطة الأصلية • الوسط: التحليل • الأخير: الرأي النقدي. عدّل أي جملة قبل ما نكمّل.</div>
      <textarea id="scriptedit" spellcheck="false"></textarea>
      <div class="hint" id="voicetime" style="text-align:right;margin:8px 0 0"></div>
      <div id="vobox" style="display:none;margin-top:12px;padding:14px;border:1px dashed var(--line);border-radius:14px">
        <b>الصوت من كولاب</b>
        <div class="hint" style="text-align:right;margin:6px 0 10px">
          ١) نزّل السكربت  ٢) افتح نوتبوك كولاب، ارفع السكربت وملف صوت المرجع، شغّل  ٣) نزّل
          <code>voiceover.zip</code> من كولاب وارفعه هنا. الصوت بيتولد على كارت كولاب، والشورت بيتجمّع على الجهاز ده.
        </div>
        <a class="dl" id="dlscript" download="script.txt" style="display:inline-block;margin-bottom:10px">نزّل السكربت</a>
        <input id="vozip" type="file" accept=".zip">
        <div class="hint" id="vostat" style="margin-top:8px"></div>
      </div>
      <button class="go" id="approve">اعتمد السكربت واعمل الفيديو</button>
    </div>

    <div class="done" id="done">
      <video id="vid" controls playsinline></video>
      <a class="dl" id="dl" download="short.mp4">نزّل الشورت</a>
    </div>
  </div>

  <footer>الشورت بيطلع رأسي 1080×1920 بترجمة عربية وصوت واضح.<br>لو الفيديو طويل أوي، بنختار أهم الأفكار ونبني عليها.</footer>
</div>

<script>
const STEPS = __STEPS__;
const UPLOAD_NOTE = __UPLOADNOTE_JS__;
const LINK_NOTE = __LINKNOTE_JS__;
let duration = 60, jobId = null, timer = null, approvalMode = false, approvedBeats = null, voiceEngine = 'edge';
const $ = id => document.getElementById(id);

document.querySelectorAll('#len button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#len button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); duration = +b.dataset.v;
  if (typeof voiceNote === 'function'){ voiceNote(); updateVoiceTime(); }
});

// The cloned voice runs on the CPU, so the wait is minutes, not seconds. The page
// says the number before the button is pressed, and the bar reports real progress.
const VOICE_RTF = 1.05 * 32, CPS = 13, HABIBI_OK = __HABIBI_OK__;
const HABIBI_REF = __HABIBI_REF__, HABIBI_EXAMPLE = __HABIBI_EXAMPLE__;
let VOICE_RTF_NOW = VOICE_RTF, RTF_MEASURED = false, VOICE_INFO = null, voiceId = null;
fetch('/api/voice').then(r => r.json()).then(v => {
  VOICE_INFO = v;
  if (v.rtf && v.habibi_ok){ VOICE_RTF_NOW = v.rtf; RTF_MEASURED = v.rtf_source === 'measured'; }
  voiceNote(); updateVoiceTime();
}).catch(() => {});
function waitText(chars){
  const m = (chars / CPS) * VOICE_RTF_NOW / 60;
  return m < 1 ? 'أقل من دقيقة' : ('حوالي ' + Math.round(m) + ' دقيقة');
}
function scriptChars(){
  const t = $('scriptedit').value.trim();
  if ($('scriptbox').classList.contains('show') && t) return t.length;
  return Math.round(duration * CPS);
}
function voiceNote(){
  const n = $('vcnote');
  const box = $('vobox');
  if (box) box.style.display = (voiceEngine === 'voiceover') ? '' : 'none';
  if (voiceEngine === 'edge'){
    n.textContent = 'الصوت العراقي الجاهز من edge-tts: بيتولد في ثواني، ومحتاج نت.';
    return;
  }
  if (voiceEngine === 'voiceover'){
    n.textContent = 'الصوت بيتولد على كارت كولاب المجاني: مش بياخد وقت على الجهاز ده خالص. تحتاج تنزّل السكربت بعد ما يظهر، وترفع ملف الصوت بعد كده.';
    return;
  }
  if (!HABIBI_OK){
    n.textContent = 'صوت بلال مش جاهز على الجهاز ده (' + __HABIBI_REASON__ + '). شغّل setup-voice.bat مرة واحدة، أو كمّل بالصوت الجاهز.';
    return;
  }
  n.textContent = (HABIBI_EXAMPLE
      ? 'المرجع الحالي: ' + HABIBI_REF + ' — صوت عراقي عام جوه الريبو، مش تسجيل بلال. حط تسجيله في voice/ref.wav ونصه في voice/ref.txt. '
      : 'المرجع الحالي: ' + HABIBI_REF + '. ') +
    'الصوت بيتولد على المعالج من غير إنترنت: شورت ' + duration + ' ثانية بياخد ' + waitText(Math.round(duration * CPS)) + '. الكاش بيخلي إعادة نفس الجملة مجانية.';
}
function updateVoiceTime(){
  const el = $('voicetime'); if(!el) return;
  if (voiceEngine !== 'habibi' || !HABIBI_OK){ el.textContent = ''; return; }
  const dev = VOICE_INFO && VOICE_INFO.device === 'cuda'
    ? ('كارت الشاشة: ' + (VOICE_INFO.device_name || VOICE_INFO.gpu_hint || 'CUDA'))
    : 'المعالج (مفيش كارت NVIDIA متاح)';
  el.textContent = 'الصوت المقلَّد بيتولد في ' + waitText(scriptChars()) + ' تقريباً — ' + dev +
    (RTF_MEASURED ? ' (سرعة مقيسة من آخر شغل)' : ' (تقدير، هيتظبط بعد أول شورت)') +
    '. سيب الصفحة مفتوحة لحد ما يخلص.';
}
document.querySelectorAll('#vce button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#vce button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); voiceEngine = b.dataset.v; voiceNote(); updateVoiceTime();
});
$('scriptedit').addEventListener('input', updateVoiceTime);
voiceNote();

let source = '__DEFAULT_SOURCE__';
document.querySelectorAll('#src button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#src button').forEach(x => x.classList.remove('on'));
  b.classList.add('on'); source = b.dataset.v;
  const up = source === 'upload';
  $('urlbox').style.display = up ? 'none' : '';
  $('filebox').style.display = up ? '' : 'none';
  $('srcnote').textContent = up ? UPLOAD_NOTE : LINK_NOTE;
});
$('file').onchange = () => {
  const f = $('file').files[0];
  $('fname').textContent = f ? f.name + ' — ' + (f.size / 1048576).toFixed(1) + ' ميجا' : '';
};

function renderSteps(step, status){
  const ol = $('steps'); ol.innerHTML = '';
  STEPS.forEach((name, i) => {
    const li = document.createElement('li');
    const done = status === 'done' || i < step;
    const now = status !== 'done' && i === step;
    li.className = done ? 'done' : (now ? 'now' : '');
    li.innerHTML = '<span class="dot">' + (done ? '✓' : '') + '</span><span>' + name + '</span>';
    ol.appendChild(li);
  });
}

function fail(msg){
  $('panel').classList.remove('show');
  $('errmsg').textContent = msg || 'حصلت مشكلة. جرّب تاني.';
  $('err').classList.add('show');
  $('go').disabled = false; $('go').textContent = 'اصنع الشورت';
  clearInterval(timer);
}

async function poll(){
  const r = await fetch('/api/status/' + jobId);
  if(!r.ok){ fail('الشغل ده مش موجود.'); return; }
  const s = await r.json();
  $('panel').classList.add('show');
  $('fill').style.width = Math.max(2, s.percent) + '%';
  $('pctnum').textContent = s.percent + '%';
  $('stage').textContent = s.status === 'done' ? 'خلصنا' : (s.status === 'queued' ? 'في الانتظار…' : (s.steps[s.step] || 'شغالين…'));
  const wn = $('waitnote');
  if (s.status === 'running' && s.step === 1){
    wn.style.display = '';
    wn.textContent = 'كتابة السكربت بدون مفتاح API قد تاخد من دقيقة لـ ٤ دقايق لأن الخدمة المجانية تقبل طلباً كل ٤٥ ثانية. لا تقفل الصفحة.';
  } else if (s.status === 'running' && s.step === 0){
    wn.style.display = '';
    wn.textContent = 'أول تشغيل فقط قد يستغرق وقتاً لتنزيل موديل التفريغ الصوتي.';
  } else {
    wn.style.display = 'none';
  }
  if (s.voice_progress && s.status === 'running'){
    const vp = s.voice_progress;
    $('stage').textContent = 'تسجيل الصوت: ' + vp.done + ' من ' + vp.total + ' مقطع';
    wn.style.display = '';
    wn.textContent = 'الصوت بيتولد على المعالج' +
      (vp.eta_seconds ? ' — فاضل حوالي ' + Math.max(1, Math.round(vp.eta_seconds / 60)) + ' دقيقة' : '') +
      '. سيب الصفحة مفتوحة.';
  }
  renderSteps(s.step, s.status);
  if(s.status === 'error'){ fail(s.error); return; }
  if(s.status === 'done' && s.script && s.script.length){
    clearInterval(timer);
    $('panel').classList.remove('show');
    $('scriptbox').classList.add('show');
    $('scriptedit').value = s.script.map(b => b.say).join('\n');
    $('wordcount').textContent = s.script.reduce((n,b)=>n+b.say.split(/\s+/).length,0) + ' كلمة' +
      (s.script_mode === 'extractive_fallback' ? ' (مقتبس من الفيديو — الخدمة المجانية مشغولة)' : '');
    $('go').disabled = false; $('go').textContent = 'اصنع الشورت';
    approvedBeats = s.script;
    $('dlscript').href = '/api/script-text/' + jobId;
    updateVoiceTime();
    return;
  }
  if(s.status === 'done' && s.download){
    clearInterval(timer);
    $('vid').src = s.download;
    $('dl').href = s.download;
    $('done').classList.add('show');
    $('go').disabled = false; $('go').textContent = 'اعمل شورت تاني';
  }
}

$('go').onclick = async () => {
  $('err').classList.remove('show');
  $('done').classList.remove('show');
  $('scriptbox').classList.remove('show');
  let r, d;
  if(source === 'upload'){
    const f = $('file').files[0];
    if(!f){ fail('اختار ملف الفيديو الأول.'); return; }
    $('go').disabled = true; $('go').textContent = 'بنرفع…';
    $('panel').classList.add('show'); $('fill').style.width = '2%'; $('pctnum').textContent = '0%';
    renderSteps(0, 'running');
    const fd = new FormData();
    fd.append('file', f);
    fd.append('duration', String(duration));
    fd.append('voice_engine', voiceEngine);
    r = await fetch('/api/script-upload', {method:'POST', body: fd});
  } else {
    const url = $('url').value.trim();
    if(!url){ fail('حط لينك الفيديو الأول.'); return; }
    $('go').disabled = true; $('go').textContent = 'بنجهّز…';
    $('panel').classList.add('show'); $('fill').style.width = '2%'; $('pctnum').textContent = '0%';
    renderSteps(0, 'running');
    r = await fetch('/api/script', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({url, duration, voice_engine: voiceEngine})
    });
  }
  d = await r.json();
  if(!r.ok){ fail(d.error); return; }
  jobId = d.job_id;
  approvalMode = true;
  $('go').textContent = 'بنجهّز…';
  timer = setInterval(poll, 1500);
  poll();
};

$('approve').onclick = async () => {
  const lines = $('scriptedit').value.split('\n').map(x => x.trim()).filter(Boolean);
  if(lines.length < 3){ fail('السكربت قصير أوي، لازم ٣ جمل على الأقل.'); return; }
  const beats = lines.map((say, i) => ({
    say,
    role: i === 0 ? 'hook' : (i === 1 ? 'clip' : (i === lines.length - 1 ? 'opinion' : 'analysis')),
    visual: (approvedBeats && approvedBeats[i] && approvedBeats[i].visual) ||
            'a person talking to camera, vertical composition, photorealistic'
  }));
  if (voiceEngine === 'voiceover' && !voiceId){
    fail('ارفع ملف الصوت من كولاب الأول (voiceover.zip)، أو غيّر الصوت.');
    return;
  }
  $('scriptbox').classList.remove('show');
  $('panel').classList.add('show');
  $('approve').disabled = true;
  const voiceDir = voiceEngine === 'voiceover' ? voiceId : null;
  const r = await fetch('/api/render', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({job_id: jobId, beats, voice_engine: voiceEngine, voice_dir: voiceDir})
  });
  const d = await r.json();
  $('approve').disabled = false;
  if(!r.ok){ fail(d.error); return; }
  jobId = d.job_id;
  timer = setInterval(poll, 1500);
  poll();
};

$('vozip').onchange = async () => {
  const f = $('vozip').files[0];
  const st = $('vostat');
  if (!f){ return; }
  st.textContent = 'بنرفع...';
  const fd = new FormData();
  fd.append('file', f);
  const r = await fetch('/api/voiceover', {method: 'POST', body: fd});
  const d = await r.json();
  if (!r.ok){ st.textContent = d.error || 'الرفع فشل.'; voiceId = null; return; }
  voiceId = d.voice_id;
  st.textContent = 'تمام: ' + d.lines + ' سطر صوت، ' + Math.round(d.seconds) + ' ثانية.';
};

$('retry').onclick = () => { $('err').classList.remove('show'); $('go').click(); };

// design preview only: /?state=progress|done|error renders that state for review
const _q = new URLSearchParams(location.search).get('state');
if (_q === 'progress'){
  $('panel').classList.add('show');
  $('fill').style.width = '62%'; $('pctnum').textContent = '62%';
  $('stage').textContent = 'تجهيز المشاهد';
  renderSteps(3, 'running');
} else if (_q === 'done'){
  $('panel').classList.add('show');
  $('fill').style.width = '100%'; $('pctnum').textContent = '100%';
  $('stage').textContent = 'خلصنا';
  renderSteps(6, 'done');
  $('done').classList.add('show');
} else if (_q === 'error'){
  fail('يوتيوب رفض تحميل الفيديو من السيرفر دلوقتي. جرّب تاني بعد شوية أو استخدم فيديو تاني.');
}
</script>
</body>
</html>
"""

UPLOAD_NOTE = ("الفيديو بيترفع على السيرفر ده وبيتعالج عليه، والملفات بتتمسح بعد ما الشورت "
               "يخلص. خطوة كتابة السكربت فقط بتبعت تفريغ الكلام النصي لخدمة كتابة مجانية "
               "على النت.") if HOSTED else (
               "الفيديو بيتعالج على الجهاز ده. خطوة كتابة السكربت فقط تبعت تفريغ الكلام النصي "
               "لخدمة كتابة مجانية على النت؛ الفيديو نفسه لا يُرفع.")
LINK_NOTE = ("لينك يوتيوب مش متاح على النسخة دي دلوقتي؛ نزّل الفيديو من جهازك وارفعه من "
             "التبويب التاني.") if LINK_DISABLED else (
             "اللينك بنجرب نجيبه؛ ولو الموقع رفض، نزّل الفيديو بنفسك وارفعه من التبويب التاني.")

PAGE = PAGE.replace("__STEPS__", json.dumps(STEPS, ensure_ascii=False))
PAGE = PAGE.replace("__UPLOADNOTE__", UPLOAD_NOTE)
PAGE = PAGE.replace("__UPLOADNOTE_JS__", json.dumps(UPLOAD_NOTE, ensure_ascii=False))
PAGE = PAGE.replace("__LINKNOTE_JS__", json.dumps(LINK_NOTE, ensure_ascii=False))
PAGE = PAGE.replace("__DEFAULT_SOURCE__", DEFAULT_SOURCE)
PAGE = PAGE.replace("__HABIBI_OK__", "true" if HABIBI.get("ok") else "false")
PAGE = PAGE.replace("__HABIBI_REASON__",
                    json.dumps((HABIBI.get("reason") or "المرجع أو الباكدجات ناقصة")[:200],
                               ensure_ascii=False))
PAGE = PAGE.replace("__HABIBI_REF__", json.dumps(HABIBI.get("ref") or "", ensure_ascii=False))
PAGE = PAGE.replace("__HABIBI_EXAMPLE__", "true" if HABIBI.get("example") else "false")
PAGE = PAGE.replace("__HABIBIATTR__", "" if HABIBI.get("ok")
                    else 'disabled title="الصوت المقلَّد مش مسطّب على الجهاز ده"')
PAGE = PAGE.replace("__LINKATTR__", 'disabled title="مش متاح على النسخة دي"' if LINK_DISABLED else "")
PAGE = PAGE.replace("__LINKBAR__",
                    '<div class="testbar">لينك يوتيوب مش متاح على النسخة دي دلوقتي، لأن يوتيوب '
                    'بيرفض التحميل من سيرفرات الاستضافة. نزّل الفيديو من جهازك وارفعه من '
                    'التبويب التاني — كل الخطوات التانية شغالة زي ما هي.</div>'
                    if LINK_DISABLED else "")
PAGE = PAGE.replace(
    "__TESTBAR__",
    '<div class="testbar">وضع تجريبي: الصفحة دي بتعرض فيديو جاهز بدل ما تشغّل الخط كامل.</div>'
    if TEST_MODE else "",
)
