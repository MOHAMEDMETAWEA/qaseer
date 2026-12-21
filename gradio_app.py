#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gradio_app.py - the same tool behind a Gradio page.

This is the face the free Hugging Face route needs: a ZeroGPU Space is Gradio-only,
and a Gradio Space is the one zero-cost host that gives a machine with enough memory
for a 1080x1920 render. The pipeline is not re-implemented here: every job is the
same `yt2short.py` command app.py runs, streamed into the page as it works.

Run locally:
    python gradio_app.py            # http://127.0.0.1:7860

Environment (same names as app.py):
    YT2SHORT_HOSTED=1          the page runs on a server, not on the visitor's machine
    YT2SHORT_LINK_DISABLED=1   YouTube fetch is off: say so in Arabic, upload only
    YT2SHORT_VOICE=...         any edge-tts voice, default ar-IQ-BasselNeural
    YT2SHORT_WHISPER_MODEL=... transcription model, default small
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import gradio as gr

BASE = Path(__file__).resolve().parent
PIPELINE = BASE / "yt2short.py"
HOSTED = os.environ.get("YT2SHORT_HOSTED") == "1"
LINK_DISABLED = os.environ.get("YT2SHORT_LINK_DISABLED") == "1"
VOICE = os.environ.get("YT2SHORT_VOICE", "ar-IQ-BasselNeural")
MAX_JOBS = int(os.environ.get("YT2SHORT_MAX_JOBS", "1"))
JOB_TTL = 3 * 3600

NOTICE_LINK_OFF = ("لينك يوتيوب مش متاح على النسخة دي دلوقتي، لأن يوتيوب بيرفض التحميل من "
                   "سيرفرات الاستضافة. نزّل الفيديو من جهازك وارفعه من التبويب التاني — "
                   "كل الخطوات التانية شغالة زي ما هي.")
NOTE_UPLOAD_HOSTED = ("الفيديو بيترفع على السيرفر ده وبيتعالج عليه، والملفات بتتمسح بعد ما "
                      "الشورت يخلص. خطوة كتابة السكربت فقط بتبعت تفريغ الكلام النصي لخدمة "
                      "كتابة مجانية على النت.")
NOTE_UPLOAD_LOCAL = ("الفيديو بيتعالج على الجهاز ده. خطوة كتابة السكربت فقط تبعت تفريغ الكلام "
                     "النصي لخدمة كتابة مجانية على النت؛ الفيديو نفسه لا يُرفع.")

JOBS = {}


def workdir_for(job_id):
    d = Path(tempfile.gettempdir()) / "qaseer_gradio" / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_old():
    root = Path(tempfile.gettempdir()) / "qaseer_gradio"
    if not root.is_dir():
        return
    now = time.time()
    for d in root.iterdir():
        try:
            if now - d.stat().st_mtime > JOB_TTL:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def make_short(source_kind, video_file, url, duration, progress=gr.Progress()):
    """One job: the real pipeline, its own log streamed back as the page's progress."""
    cleanup_old()
    if source_kind == "لينك يوتيوب" and not LINK_DISABLED:
        url = (url or "").strip()
        if not url:
            raise gr.Error("حط لينك الفيديو الأول.")
        if not url.lower().startswith("http"):
            url = "https://" + url
        source_args = [url]
    else:
        if not video_file:
            raise gr.Error("اختار ملف الفيديو الأول.")
        source_args = ["--file", str(video_file)]

    job_id = uuid.uuid4().hex[:10]
    wd = workdir_for(job_id)
    out = wd / "short.mp4"
    cmd = [sys.executable, str(PIPELINE)] + source_args + [
        "--duration", str(int(duration)),
        "--source-clips",
        "--framing", "facecrop",
        "--voice", VOICE,
        "--workdir", str(wd),
        "-o", str(out),
    ]

    log_lines = []
    yield ("بنجهّز الشغل…", None, None)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            cwd=str(BASE), env={**os.environ, "PYTHONUTF8": "1"})
    last_push = 0.0
    for line in proc.stdout:
        log_lines.append(line.rstrip())
        log_lines[:] = log_lines[-40:]
        now = time.time()
        if now - last_push > 1.5:
            last_push = now
            progress(min(0.95, 0.05 + len(log_lines) / 90.0), desc=arabic_step(line))
            yield (f"{arabic_step(line)}\n\n{line.strip()[:160]}", None, None)
    code = proc.wait()
    if code != 0 or not out.exists():
        raise gr.Error(friendly(log_lines))
    progress(1.0, desc="خلصنا")
    yield ("خلصنا. الشورت جاهز تحت.", str(out), str(out))


def arabic_step(line):
    low = (line or "").lower()
    if "pulling transcript" in low or "transcript loaded" in low:
        return "بنقرا الفيديو"
    if "writing the arabic script" in low:
        return "بنكتب السكربت"
    if "synthesising the voice" in low or "narration:" in low:
        return "بنسجّل الصوت"
    if "cutting" in low or "scanned" in low or "footage" in low:
        return "بنقطّع المشاهد"
    if "karaoke" in low or "caption" in low:
        return "بنظبط الترجمة"
    if "assembling" in low or "encode" in low:
        return "بنجمّع الفيديو"
    return "شغالين…"


FRIENDLY = [
    ("could not hear enough speech|no subtitle|no captions",
     "الفيديو ده مفيهوش كلام مفهوم أقدر أشتغل عليه."),
    ("sign in to confirm|confirm you",
     "يوتيوب طلب تحقق بشري للفيديو ده. جرّب فيديو تاني."),
    ("usable sentences|fewer than five",
     "الفيديو ده كلامه قليل أوي عشان يطلع منه شورت. جرّب فيديو أطول."),
    ("no usable stretch|frontal footage",
     "مش لاقي لقطة ثابتة للوش في الفيديو ده. جرّب فيديو فيه متكلم قدام الكاميرا."),
    ("script provider|free limit|rate limit|429",
     "خدمة كتابة السكربت مشغولة دلوقتي. استنى دقيقة وجرّب تاني."),
    ("ffmpeg", "حصلت مشكلة في تركيب الفيديو. جرّب تاني."),
]


def friendly(lines):
    text = "\n".join(lines).lower()
    for pattern, msg in FRIENDLY:
        if re.search(pattern, text):
            return msg
    return "حصلت مشكلة وأنا بصنع الشورت. جرّب تاني، ولو اتكررت جرّب فيديو تاني."


CSS = """
.gradio-container {max-width: 680px !important; margin: 0 auto !important;}
body, .gradio-container {font-family: 'Cairo', system-ui, sans-serif;}
#head {text-align: center; margin-bottom: 4px}
#head h1 {font-size: 30px; margin-bottom: 2px}
#head p {color: #9a9ab0; margin-top: 0}
#notice {background: rgba(255,193,7,.12); border: 1px solid rgba(255,193,7,.35);
         color: #ffe08a; border-radius: 12px; padding: 10px 14px; font-size: 13px}
"""


GRADIO_MAJOR = int(gr.__version__.split(".")[0])
# Gradio 6 moved css/theme from Blocks() to launch(); 4 and 5 only take them on Blocks().
LOOK = dict(css=CSS, theme=gr.themes.Base(primary_hue="violet", neutral_hue="slate"))


def build():
    with gr.Blocks(**({} if GRADIO_MAJOR >= 6 else LOOK),
                   title="قصير — من فيديو طويل لشورت جاهز") as demo:
        gr.HTML('<div id="head"><h1>قصير</h1><p>فيديو داخل، شورت رأسي ١٠٨٠×١٩٢٠ بترجمة عربية '
                'محروقة وصوت عراقي خارج.</p></div>')
        if LINK_DISABLED:
            gr.HTML(f'<div id="notice">{NOTICE_LINK_OFF}</div>')

        kind = gr.Radio(["ارفع الفيديو", "لينك يوتيوب"],
                        value="ارفع الفيديو", label="المصدر",
                        interactive=True)
        video = gr.File(label="ملف الفيديو من جهازك", file_types=["video", "audio"])
        url = gr.Textbox(label="لينك يوتيوب", placeholder="https://www.youtube.com/watch?v=...",
                         visible=False)
        gr.Markdown(NOTE_UPLOAD_HOSTED if HOSTED else NOTE_UPLOAD_LOCAL)
        duration = gr.Radio([30, 60, 90], value=60, label="طول الشورت (ثانية)")
        go = gr.Button("اصنع الشورت", variant="primary")
        status = gr.Textbox(label="الخطوات", lines=8, interactive=False)
        out_video = gr.Video(label="الشورت الجاهز")
        out_file = gr.File(label="نزّل الشورت")

        def switch(k):
            is_link = (k == "لينك يوتيوب") and not LINK_DISABLED
            return gr.update(visible=is_link), gr.update(visible=not is_link)

        kind.change(switch, inputs=kind, outputs=[url, video])
        go.click(make_short, inputs=[kind, video, url, duration],
                 outputs=[status, out_video, out_file], show_progress="hidden")
    return demo


if __name__ == "__main__":
    app = build().queue(default_concurrency_limit=MAX_JOBS)
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")),
               **({} if GRADIO_MAJOR < 6 else LOOK))
