#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
streamlit_app.py - the same tool behind a Streamlit page.

Streamlit Community Cloud is the one free host that does not ask for a card, and it
lets a repo install apt packages (packages.txt), which is how ffmpeg gets in. The
pipeline is not re-implemented: every job is the same `yt2short.py` command app.py and
gradio_app.py run, streamed into the page as it works.

Environment (same names everywhere):
    YT2SHORT_HOSTED=1          the page runs on a server, not on the visitor's machine
    YT2SHORT_LINK_DISABLED=1   YouTube fetch is off: say so in Arabic, upload only
    YT2SHORT_VOICE=...         any edge-tts voice, default ar-IQ-BasselNeural
    YT2SHORT_WHISPER_MODEL=... transcription model, default small
"""

import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent
PIPELINE = BASE / "yt2short.py"


def flag(name):
    """Streamlit Community Cloud hands configuration over as secrets, not env vars."""
    if os.environ.get(name) == "1":
        return True
    try:
        return str(st.secrets.get(name, "")).strip() in ("1", "true", "True")
    except Exception:
        return False


# This entry point exists to be hosted, so the hosted wording is the default: on a server
# the old caption ("the video never leaves this machine") would simply be false.
HOSTED = flag("YT2SHORT_HOSTED") or not flag("YT2SHORT_LOCAL")
# YouTube refuses the download from a hosting IP: two different videos both came back
# "HTTP Error 429: Too Many Requests" on the subtitle fetch, the proxy answered 403 and the
# watch-page fallback returned non-JSON. So on a server the link path is off and the page says
# why in Arabic, unless a later secret turns it back on once that is solved.
# Measured on the host, 22 Dec: yt-dlp is refused (bot check), the one public Invidious
# instance that still answers refuses the hosting IP with 403 on every one of three tries, and
# youtube.com rate-limits the watch page with 429. Twenty other resolvers were either dead, key
# gated or turnstile gated. So on a server the link stays off and the page says so in Arabic,
# with a downloader a phone can use. YT2SHORT_LINK_ENABLED turns it back on the day one of those
# routes answers from a hosting address.
LINK_DISABLED = flag("YT2SHORT_LINK_DISABLED") or (HOSTED and not flag("YT2SHORT_LINK_ENABLED"))
VOICE = os.environ.get("YT2SHORT_VOICE", "ar-IQ-BasselNeural")

NOTICE_LINK_OFF = ("لينك يوتيوب مش بيشتغل من النسخة دي: يوتيوب بيرفض التنزيل من سيرفرات "
                   "الاستضافة. نزّل الفيديو على تليفونك الأول، وبعدها ارفعه من هنا — "
                   "كل الخطوات التانية شغالة زي ما هي. "
                   '<a href="https://cobalt.tools/" target="_blank" rel="noopener">'
                   "افتح صفحة تنزيل الفيديو ←</a>")
NOTE_UPLOAD_HOSTED = ("الفيديو بيترفع على السيرفر ده وبيتعالج عليه، والملفات بتتمسح بعد ما "
                      "الشورت يخلص. لو اخترت التعليق العراقي، تفريغ الكلام بيتبعت لخدمة "
                      "كتابة مجانية على النت.")
NOTE_UPLOAD_LOCAL = ("الفيديو بيتعالج على الجهاز ده. خطوة كتابة السكربت فقط تبعت تفريغ الكلام "
                     "النصي لخدمة كتابة مجانية على النت؛ الفيديو نفسه لا يُرفع.")

STEPS = {
    "pulling transcript": "بنقرا الفيديو",
    "transcript loaded": "بنقرا الفيديو",
    "writing the arabic script": "بنكتب السكربت",
    "synthesising the voice": "بنسجّل الصوت",
    "narration:": "بنسجّل الصوت",
    "scanned": "بنقطّع المشاهد",
    "cutting": "بنقطّع المشاهد",
    "karaoke": "بنظبط الترجمة",
    "caption": "بنظبط الترجمة",
    "assembling": "بنجمّع الفيديو",
    "qa:": "بنجمّع الفيديو",
}

FRIENDLY = [
    # a link that could not be pulled is its own failure, not a busy writing service: say what
    # happened and give the step that does work from a phone
    ("no proxy instance answered|refused the download|no proxy instance",
     "يوتيوب رفض تنزيل الفيديو ده من السيرفر. نزّل الفيديو على تليفونك وارفعه من هنا — "
     "ده بيمشي في دقيقة، وكل الخطوات التانية زي ما هي."),
    ("could not hear enough speech|no subtitle|no captions",
     "الفيديو ده مفيهوش كلام مفهوم أقدر أشتغل عليه."),
    ("sign in to confirm|confirm you", "يوتيوب طلب تحقق بشري للفيديو ده. جرّب فيديو تاني."),
    ("usable sentences|fewer than five",
     "الفيديو ده كلامه قليل أوي عشان يطلع منه شورت. جرّب فيديو أطول."),
    ("no usable stretch|frontal footage",
     "مش لاقي لقطة ثابتة للوش في الفيديو ده. جرّب فيديو فيه متكلم قدام الكاميرا."),
    ("script provider|free limit|rate limit|429",
     "خدمة كتابة السكربت مشغولة دلوقتي. استنى دقيقة وجرّب تاني."),
    ("ffmpeg", "حصلت مشكلة في تركيب الفيديو. جرّب تاني."),
]


def arabic_step(line):
    low = (line or "").lower()
    for needle, label in STEPS.items():
        if needle in low:
            return label
    return "شغالين…"


def friendly(lines):
    import re
    text = "\n".join(lines).lower()
    for pattern, msg in FRIENDLY:
        if re.search(pattern, text):
            return msg
    return "حصلت مشكلة وأنا بصنع الشورت. جرّب تاني، ولو اتكررت جرّب فيديو تاني."


def poster_for(video_path):
    """A still from the short, for the page.

    The pipeline's first frame is black (measured: mean luminance 0.0 at 0s, the face by 1.5s),
    so a player sitting at 0:00 is an empty rectangle and a client reads that as a broken video.
    Streamlit's st.video has no poster argument, so the still is shown above the player.
    """
    thumb = Path(video_path).with_name("poster.jpg")
    if not thumb.exists():
        try:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "1.5", "-i", str(video_path),
                            "-frames:v", "1", "-vf", "scale=540:-2", "-q:v", "4", str(thumb)],
                           check=False, timeout=90)
        except Exception:
            return None
    return thumb if thumb.exists() else None


def run_job(source_args, duration, box, keep_audio=False):
    job_id = uuid.uuid4().hex[:10]
    wd = Path(tempfile.gettempdir()) / "qaseer_streamlit" / job_id
    wd.mkdir(parents=True, exist_ok=True)
    out = wd / "short.mp4"
    cmd = [sys.executable, str(PIPELINE)] + source_args + [
        "--duration", str(int(duration)),
        "--source-clips",
        "--framing", "facecrop",
        "--voice", VOICE,
        "--workdir", str(wd),
        "-o", str(out),
    ]
    if keep_audio:
        cmd.append("--keep-audio")
    lines = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            cwd=str(BASE),
                            env={**os.environ, "PYTHONUTF8": "1",
                                 # a hosted box has ~1 GB: the medium model cannot fit, and the
                                 # pipeline would spend a minute failing before trying small
                                 "YT2SHORT_WHISPER_MODEL":
                                     os.environ.get("YT2SHORT_WHISPER_MODEL", "small")})
    for line in proc.stdout:
        lines.append(line.rstrip())
        # the host's own log keeps the whole pipeline run, not just the tail the page shows
        print("pipeline:", line.rstrip()[:400], flush=True)
        box.write(f"**{arabic_step(line)}**  \n`{line.strip()[:140]}`")
    code = proc.wait()
    if code != 0 or not out.exists():
        tail = " | ".join(x.strip() for x in lines[-40:])[:1800]
        print("qaseer job failed:", tail, flush=True)
        raise RuntimeError(f"{friendly(lines)}\n\n({tail})")
    return out


st.set_page_config(page_title="قصير — من فيديو طويل لشورت جاهز", layout="centered")
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');
  html, body, [class*="css"] {font-family: 'Cairo', system-ui, sans-serif;}
  .block-container {max-width: 720px; padding-top: 2rem;}
  h1, h2, h3, p, label, div {text-align: right; direction: rtl;}
  .stButton>button {width: 100%; font-weight: 700; font-size: 17px; padding: .8rem;}
  .notice {background: rgba(255,193,7,.12); border: 1px solid rgba(255,193,7,.35);
           color: #8a6d1a; border-radius: 12px; padding: 10px 14px; font-size: 14px;}
</style>
""", unsafe_allow_html=True)

st.title("قصير")
st.caption("فيديو داخل، شورت رأسي ١٠٨٠×١٩٢٠ بترجمة عربية محروقة، والصوت على اختيارك.")

if LINK_DISABLED:
    st.markdown(f'<div class="notice">{NOTICE_LINK_OFF}</div>', unsafe_allow_html=True)

err = None   # read after the button block, so it must exist on every page load
SOURCES = ["ارفع الفيديو"] if LINK_DISABLED else ["ارفع الفيديو", "لينك يوتيوب"]
kind = st.radio("المصدر", SOURCES, horizontal=True, index=0)
uploaded = None
url = ""
if kind == "لينك يوتيوب" and not LINK_DISABLED:
    url = st.text_input("لينك يوتيوب", placeholder="https://www.youtube.com/watch?v=...")
else:
    uploaded = st.file_uploader("ملف الفيديو من جهازك", type=["mp4", "mov", "mkv", "webm",
                                                              "m4v", "mp3", "wav", "m4a"])
st.caption(NOTE_UPLOAD_HOSTED if HOSTED else NOTE_UPLOAD_LOCAL)
duration = st.radio("طول الشورت (ثانية)", [30, 60, 90], index=1, horizontal=True)
# the client's own sound first: the narration replaces whatever his clip sounds like, which
# is the first thing he complained about. The Iraqi voice stays one tap away.
AUDIO_KEEP = "صوت الفيديو الأصلي"
AUDIO_VOICE = "تعليق عراقي"
audio_choice = st.radio("الصوت", [AUDIO_KEEP, AUDIO_VOICE], index=0, horizontal=True)

# the finished short has to outlive a rerun. Streamlit reruns the whole script on almost any
# interaction, so a result held only in a local variable disappears the moment the client taps
# anything or the connection blips - after four minutes of waiting. Keep it in session state.
if "short_path" not in st.session_state:
    st.session_state.short_path = None
if "short_label" not in st.session_state:
    st.session_state.short_label = ""

if st.button("اصنع الشورت", type="primary"):
    source_args = None
    label = ""
    if kind == "لينك يوتيوب" and not LINK_DISABLED:
        if not url.strip():
            st.error("حط لينك الفيديو الأول.")
        else:
            source_args = [url.strip() if url.strip().startswith("http")
                           else "https://" + url.strip()]
            label = "لينك يوتيوب"
    else:
        if uploaded is None:
            st.error("اختار ملف الفيديو الأول.")
        else:
            tmp = Path(tempfile.gettempdir()) / f"upload_{uuid.uuid4().hex[:8]}{Path(uploaded.name).suffix}"
            tmp.write_bytes(uploaded.getbuffer())
            source_args = ["--file", str(tmp)]
            label = uploaded.name
    if source_args:
        out = None
        st.session_state.short_path = None   # a new job replaces the old short, not stacks on it
        err = None
        with st.status("بنجهّز الشغل…", expanded=True) as box:
            try:
                out = run_job(source_args, duration, box,
                              keep_audio=(audio_choice == AUDIO_KEEP))
            except Exception as e:
                err = str(e)
                box.update(label="حصلت مشكلة", state="error")
            else:
                box.update(label="خلصنا. الشورت جاهز تحت.", state="complete")
                st.session_state.short_path = str(out)
                _audio_word = "صوته الأصلي" if audio_choice == AUDIO_KEEP else "تعليق عراقي"
                st.session_state.short_label = f"{label} · {duration} ثانية · {_audio_word}"

# the reason has to be readable: inside the status box it is hidden the moment the box
# collapses, which is exactly when the client needs it
if err:
    st.error("ما قدرناش نطلع شورت من الفيديو ده. جرّب فيديو تاني — الأحسن واحد فيه وش "
             "واضح وحد بيتكلم، والصوت مسموع.")
    with st.expander("تفاصيل تقنية"):
        st.code(err[-1500:])

# rendered from session state, outside the button block and outside the status box:
#  - outside the status box because a completed status box collapses and hides its children
#    (first hosted run made the short and showed only a tick)
#  - outside the button block because the next rerun would otherwise wipe the finished video
short_path = st.session_state.get("short_path")
if short_path and Path(short_path).exists():
    # which source and which length this short was made from: a client who made two needs to
    # know which one he is looking at
    st.caption(st.session_state.get("short_label", ""))
    poster = poster_for(short_path)
    if poster:
        st.image(str(poster), width="stretch")
    st.video(short_path)
    # no mime argument on purpose: the kwarg was renamed across Streamlit versions
    # (mime / mime_type) and a wrong one raises TypeError after a successful render,
    # which is the worst possible moment to lose the run
    st.download_button("نزّل الشورت", Path(short_path).read_bytes(), file_name="short.mp4")
