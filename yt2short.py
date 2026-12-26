#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yt2short - one YouTube link in, one finished vertical Arabic short out.

Pipeline (no step needs a human, no paid or recurring service is required):
  1. ingest   : pull the source video's title + transcript (yt-dlp, then the
                public instance, then the watch page's own captions, then the
                audio transcribed with whisper), or a transcript file you have
  2. script   : an LLM analyses the transcript and writes a short Iraqi-Arabic
                script as beats (hook, clip, analysis, opinion), checked against
                the client's structure rules. With no key the keyless public
                endpoint writes it, and a hook that fails the gate is rebuilt
                from the source instead of refusing the video
  3. voice    : text-to-speech for every beat - edge-tts (default), the cloned
                Habibi-TTS IRQ backend, or pre-rendered lines via --voice-dir
  4. footage  : cuts taken from the source video itself. This build has no
                generated-image renderer: the old per-beat scene path is gone
  5. captions : Arabic captions timed to the voice (word boundaries requested
                from edge-tts), burned into the frame
  6. assembly : ffmpeg - source cuts, burned captions, narration,
                loudness-normalised 1080x1920 mp4 ready to publish

Usage:
  python3 yt2short.py "https://www.youtube.com/watch?v=XXXX" -o short.mp4
  python3 yt2short.py URL --transcript transcript.txt --title "Source title"
  python3 yt2short.py URL --source-clips      # cut the source video (the only footage path here)

Providers (all optional):
  OPENAI_API_KEY + OPENAI_BASE_URL   any OpenAI-compatible LLM endpoint
  GEMINI_API_KEY                     Google AI Studio free key
  GROQ_API_KEY                       Groq free key
  (with none of them the script step uses the keyless public endpoint)
"""

import argparse
import difflib
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import hashlib
import html
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

FONT = "Noto Sans Arabic"     # bundled TTF, declared family name
# what actually produced the narration this run: the QA report must say the truth,
# including when the cloned backend fell back to edge-tts
VOICE_KIND = "synthesized (edge-tts)"
W, H, FPS = 1080, 1920, 30
GAP = 0.28          # silence between beats, seconds
LEAD = 0.35         # silence before the first beat


# ---------------------------------------------------------------- utilities
def log(msg):
    print(f"[yt2short] {msg}", flush=True)


def _path_stamp(*parts):
    """A stable fragment for a temp cache filename.

    Built-in hash() is salted per process (PYTHONHASHSEED), so a name made from it
    changes on every run and a cache written by one run is never found by the next.
    sha256 of the same input is the same string in every process.
    """
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode != 0:
        raise RuntimeError(f"command failed (rc={p.returncode}): {' '.join(cmd)}\n"
                           f"{(p.stderr or '')[-2000:]}{(p.stdout or '')[-500:]}")
    return p


def ffprobe_duration(path):
    p = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)])
    return float(p.stdout.strip())


def http_get(url, timeout=90, headers=None):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def http_post(url, payload, headers, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "Mozilla/5.0",
                                          **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ------------------------------------------------------------------ ingest
def parse_json3(text):
    data = json.loads(text)
    out = []
    for ev in data.get("events", []):
        segs = ev.get("segs") or []
        piece = "".join(s.get("utf8", "") for s in segs)
        piece = piece.replace("\n", " ").strip()
        if piece:
            out.append(piece)
    return " ".join(out)


def parse_json3_timed(text):
    """The caption track with its times, grouped into sentence-sized pieces."""
    data = json.loads(text)
    evs = []
    for ev in data.get("events", []):
        piece = "".join(sg.get("utf8", "") for sg in (ev.get("segs") or []))
        piece = piece.replace("\n", " ").strip()
        if not piece:
            continue
        start = (ev.get("tStartMs") or 0) / 1000.0
        dur = (ev.get("dDurationMs") or 0) / 1000.0
        evs.append({"start": start, "end": start + max(0.4, dur), "t": piece})
    out, cur = [], None
    for e in evs:
        if cur is None:
            cur = dict(e)
            continue
        gap = e["start"] - cur["end"]
        words = len(cur["t"].split())
        if gap > 0.6 and words >= 5 or words >= 14:
            out.append(cur)
            cur = dict(e)
        else:
            cur["t"] = cur["t"] + " " + e["t"]
            cur["end"] = e["end"]
    if cur:
        out.append(cur)
    return out


def parse_vtt_timed(text):
    """VTT with times, grouped into sentence-sized pieces."""
    def secs(t):
        h, m, rest = t.split(":")
        return int(h) * 3600 + int(m) * 60 + float(rest.replace(",", "."))
    cues = []
    emitted = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.splitlines() if l.strip()]
        if not lines or "-->" not in block:
            continue
        for i, l in enumerate(lines):
            if "-->" in l:
                a, b = [x.strip() for x in l.split("-->")[:2]]
                body = " ".join(lines[i + 1:])
                body = html.unescape(re.sub(r"<[^>]+>", "", body))
                body = body.replace(">>", " ").replace("\u200f", " ")
                body = re.sub(r"\s+", " ", body).strip()
                # auto-captions roll: each cue repeats the tail of the one before it
                bw = body.split()
                k = min(len(bw), len(emitted))
                while k > 0 and bw[:k] != emitted[-k:]:
                    k -= 1
                bw = bw[k:]
                if not bw:
                    continue
                emitted.extend(bw)
                cues.append({"start": secs(a), "end": secs(b), "t": " ".join(bw)})
                break
    out, cur = [], None
    for c in cues:
        if cur is None:
            cur = dict(c)
            continue
        gap = c["start"] - cur["end"]
        words = len(cur["t"].split())
        if (gap > 0.6 and words >= 5) or words >= 14:
            out.append(cur)
            cur = dict(c)
        else:
            cur["t"] = cur["t"] + " " + c["t"]
            cur["end"] = c["end"]
    if cur:
        out.append(cur)
    return out


def split_sentences(segs):
    """One sentence per beat: a merged caption chunk is split at its own full stops, and
    the times are divided by word share, which is close enough for a cut point."""
    out = []
    for sg in segs:
        parts = [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", sg["t"]) if x.strip()]
        if not parts:
            continue
        total = sum(len(x.split()) for x in parts) or 1
        t = float(sg["start"])
        span = max(0.4, float(sg["end"]) - t)
        for piece in parts:
            share = len(piece.split()) / total
            out.append({"start": round(t, 2), "end": round(t + span * share, 2), "t": piece})
            t += span * share
    return out


def caption_segments(url):
    """The video's own caption track with times: better Arabic than a small whisper model
    on Iraqi speech, and it already knows when each sentence is said."""
    vid = video_id_of(url)
    if not vid:
        raise RuntimeError("not a YouTube link")
    tracks = json.loads(_proxy_get(f"/api/v1/captions/{vid}").decode("utf-8", "ignore")).get("captions", [])
    if not tracks:
        raise RuntimeError("no caption track on the proxy")
    ar = [t for t in tracks if (t.get("languageCode") or "").startswith("ar")]
    track = (ar or tracks)[0]
    # this proxy lists tracks with a relative "url", not a full "baseUrl"
    path = track.get("url") or track.get("baseUrl") or ""
    if path.startswith("http"):
        cap = http_get(path + ("&" if "?" in path else "?") + "fmt=json3").decode(
            "utf-8", "ignore")
    else:
        cap = _proxy_get(path + ("&" if "?" in path else "?") + "fmt=json3").decode(
            "utf-8", "ignore")
    if cap.lstrip().startswith("{"):
        segs = parse_json3_timed(cap)
    else:
        segs = split_sentences(parse_vtt_timed(cap))
    log(f"caption track {track.get('languageCode')} ({track.get('label','')!r}): "
        f"{len(segs)} sentences with times")
    return segs


def parse_vtt(text):
    lines, seen = [], set()
    for raw in text.splitlines():
        s = raw.strip()
        if not s or "-->" in s or s.startswith("WEBVTT") or s.isdigit():
            continue
        s = re.sub(r"<[^>]+>", "", s)
        if s and s not in seen:
            seen.add(s)
            lines.append(s)
    return " ".join(lines)


SPEECH_MIN_WORDS = 40


def check_speech(transcript, broll=False):
    """Does this upload carry enough speech to work from?

    A talking-head source has to: the script is written from what is said. B-roll does
    not - the footage carries no speech by nature and the words come from a script the
    client supplies - so --broll says so out loud instead of making the operator paste a
    transcript of words that were never spoken to get past the gate.
    """
    words = len((transcript or "").split())
    if broll:
        log(f"b-roll source: no speech expected ({words} words in the audio), "
            f"the speech gate is skipped")
        return True
    if words < SPEECH_MIN_WORDS:
        raise RuntimeError("could not hear enough speech in that file")
    return True


def check_broll_script(broll, has_script):
    """A b-roll upload has no words to write a script from: without one, say so plainly."""
    if broll and not has_script:
        raise SystemExit(
            "yt2short: --broll means the upload carries no speech, so there is nothing to "
            "write a script from. Pass --script-file with the lines to say.")
    return True


def clean_transcript(text):
    text = re.sub(r"\[[^\]]{1,40}\]", " ", text)          # [Music] [Applause]
    text = re.sub(r"\([^)]{1,40}\)", " ", text)           # (Applause)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


COOKIES = os.environ.get("YT2SHORT_COOKIES")   # path to a Netscape cookies.txt


def cookie_args():
    """yt-dlp args for a cookies file the *user* supplied. Empty when none."""
    if COOKIES and Path(COOKIES).exists():
        return ["--cookies", str(Path(COOKIES))]
    return []


def transcribe_file(path, model_name=None):
    """Speech to text for an uploaded video/audio file, fully local.

    Runs in a child process: whisper holds hundreds of MB, and keeping that memory
    in the main process makes the later ffmpeg encode get killed on a small machine.
    """
    if os.environ.get("YT2SHORT_IN_CHILD") != "1":
        # medium is the accurate default but it needs about 8 GB of RAM; on a smaller
        # machine the child process is killed and the run dies with no explanation.
        # Try the requested model, then fall back to small once, and say so in the log.
        requested = (model_name or os.environ.get("YT2SHORT_WHISPER_MODEL", "medium") or "medium")
        candidates = [requested]
        if requested not in ("small", "base", "tiny"):
            candidates.append("small")
        last = ""
        for name in candidates:
            out = Path(tempfile.gettempdir()) / f"tr_{_path_stamp(path)}.txt"
            env = dict(os.environ, YT2SHORT_IN_CHILD="1", YT2SHORT_WHISPER_MODEL=name)
            p = subprocess.run([sys.executable, __file__, "--transcribe-only", str(path),
                                "--transcribe-out", str(out)],
                               capture_output=True, text=True, env=env, timeout=3600)
            if p.returncode == 0 and out.exists():
                text = out.read_text(encoding="utf-8")
                out.unlink(missing_ok=True)
                if name != requested:
                    log(f"whisper-{requested} did not fit on this machine (the transcription "
                        f"process was stopped, usually for memory); used whisper-{name} instead. "
                        f"The script and captions come from {name}, so expect more word errors.")
                return text
            last = (p.stderr or "")[-300:]
            if name != candidates[-1]:
                log(f"whisper-{name} failed ({(last or 'stopped').strip()[:120]}); "
                    f"retrying with whisper-{candidates[-1]}")
        raise RuntimeError(f"transcription failed: {last}")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError(
            "transcription needs faster-whisper (pip install faster-whisper)")
    name = model_name or os.environ.get("YT2SHORT_WHISPER_MODEL", "medium")
    lang = (os.environ.get("YT2SHORT_WHISPER_LANG", "ar") or "").strip() or None
    beam = int(os.environ.get("YT2SHORT_WHISPER_BEAM", "5"))
    # the transcript is the product: a language hint and a real beam cost seconds and
    # are the difference between readable Arabic and transliterated nonsense
    log(f"transcribing {Path(path).name} with whisper-{name} "
        f"(language {lang or 'auto'}, beam {beam})")
    model = WhisperModel(name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(str(path), vad_filter=True, language=lang,
                                      beam_size=beam, condition_on_previous_text=False)
    segs = [(float(seg.start), float(seg.end), seg.text.strip())
            for seg in segments if seg.text.strip()]
    text = " ".join(t for _a, _b, t in segs)
    timed_out = os.environ.get("YT2SHORT_TIMED_OUT")
    if timed_out:
        try:
            Path(timed_out).write_text(
                "\n".join(json.dumps({"start": round(a, 2), "end": round(b, 2), "t": t},
                                     ensure_ascii=False) for a, b, t in segs),
                encoding="utf-8")
        except Exception as e:
            log(f"could not write timed transcript ({str(e)[:60]})")
    # the model holds hundreds of MB; release it before ffmpeg runs or the encode
    # can be killed for memory on a small machine
    del model
    import gc
    gc.collect()
    log(f"transcript: {len(text.split())} words (language {info.language})")
    return text


def transcribe_timed(path):
    """The same local whisper pass, keeping the times: the picture has to be cut where the
    source actually says what the beat says, not spread evenly across the video."""
    try:
        stamp = f"{path}:{Path(path).stat().st_size}:{int(Path(path).stat().st_mtime)}"
    except Exception:
        stamp = str(path)
    cache = Path(tempfile.gettempdir()) / f"timed_cache_{_path_stamp(stamp)}.json"
    if cache.exists():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            log(f"timed transcript from cache: {len(d['segs'])} segments")
            return d["text"], d["segs"]
        except Exception:
            pass
    out = Path(tempfile.gettempdir()) / f"tr_timed_{_path_stamp(path)}.jsonl"
    old = os.environ.get("YT2SHORT_TIMED_OUT")
    os.environ["YT2SHORT_TIMED_OUT"] = str(out)
    try:
        text = transcribe_file(path)
    finally:
        if old is None:
            os.environ.pop("YT2SHORT_TIMED_OUT", None)
        else:
            os.environ["YT2SHORT_TIMED_OUT"] = old
    segs = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                segs.append(json.loads(line))
            except Exception:
                pass
        out.unlink(missing_ok=True)
    log(f"timed transcript: {len(segs)} segments")
    try:
        cache.write_text(json.dumps({"text": text, "segs": segs}, ensure_ascii=False),
                         encoding="utf-8")
    except Exception:
        pass
    return text, segs


def extractive_script(segs, n_beats=6):
    """A whole script built only from the source's own sentences, in its own order.

    Every beat is a contiguous slice of what the source says, so nothing can be invented
    and the traceability question does not arise. This is the path for a night when no
    model can be reached: a file carrying the client's own words beats no file.
    """
    sents = [{"t": (x.get("t") or "").strip(), "start": float(x["start"]),
              "end": float(x["end"])} for x in segs if (x.get("t") or "").strip()]
    # the caption track cuts sentences mid-phrase: a short piece with no full stop is a
    # fragment, and a fragment in his own video is the thing he screenshots. Join it to
    # the line that completes it.
    merged = []
    i = 0
    while i < len(sents):
        x = dict(sents[i])
        # join FORWARD: a fragment like "ياسين" is the start of the next sentence, not the
        # end of the previous one
        while (len(x["t"].split()) < 5
               and not x["t"].rstrip().endswith((".", "!", "؟", "?"))
               and i + 1 < len(sents)):
            i += 1
            x["t"] = x["t"].rstrip() + " " + sents[i]["t"]
            x["end"] = sents[i]["end"]
        merged.append(x)
        i += 1
    # a line that does not end on a full stop is mid-clause: take the next line too
    joined = []
    i = 0
    while i < len(merged):
        x = dict(merged[i])
        while (not x["t"].rstrip().endswith((".", "!", "؟", "?")) and i + 1 < len(merged)
               and len(x["t"].split()) < 26):
            i += 1
            x["t"] = x["t"].rstrip() + " " + merged[i]["t"]
            x["end"] = merged[i]["end"]
        joined.append(x)
        i += 1
    merged = joined
    # a trailing fragment joins the line before it
    if len(merged) > 1 and len(merged[-1]["t"].split()) < 4:
        merged[-2]["t"] = merged[-2]["t"].rstrip() + " " + merged[-1]["t"]
        merged[-2]["end"] = merged[-1]["end"]
        merged.pop()
    sents = merged

    # YouTube's auto-captions carry no punctuation at all on long videos, so a whole
    # stretch of speech arrives as one enormous "sentence". The 4-24 word window further
    # down then throws every one of them away and the run dies on "only 0 usable
    # sentences after the hook". Cut a long line into ~12-word beats instead, keeping each
    # beat's share of the line's own timings, so the words and their order stay the
    # source's. This runs before the "fewer than five sentences" check so a video that
    # arrives as three run-on blocks is measured by the beats it can actually yield.
    def split_long(items, limit=24, size=12):
        out = []
        for it in items:
            words = it["t"].split()
            if len(words) <= limit:
                out.append(dict(it))
                continue
            span = max(0.01, it["end"] - it["start"])
            total = len(words)
            # even pieces, never a two-word tail: a tail that short is what the hook and
            # the opinion pick as "the shortest line", and a hook of two words is not a hook
            n = max(1, math.ceil(total / size))
            base, extra = divmod(total, n)
            idx = 0
            for k in range(n):
                ln = base + (1 if k < extra else 0)
                piece = words[idx:idx + ln]
                a = it["start"] + span * idx / total
                b = it["start"] + span * (idx + ln) / total
                out.append({"t": " ".join(piece), "start": round(a, 2), "end": round(b, 2)})
                idx += ln
        return out

    sents = split_long(sents)
    if len(sents) < 5 and not any(re.search(r"[.!\u061f?\u060c;:\u061b]", x["t"]) for x in sents):
        # whisper's Arabic output often carries no punctuation at all, so the sentence
        # merging above collapses a whole video into three run-on lines and the tool
        # refuses a file it could perfectly well cut. Fall back to the transcriber's own
        # segment boundaries: still the source's words, still in the source's order.
        seg_sents = [{"t": (x.get("t") or "").strip(), "start": float(x["start"]),
                      "end": float(x["end"])} for x in segs if (x.get("t") or "").strip()]
        if len(seg_sents) > len(sents):
            sents = split_long(seg_sents)
    if len(sents) < 5:
        raise RuntimeError(
            f"this video only has {len(sents)} sentences, and a short needs at least five "
            f"to build beats from. Use a longer video (60 seconds of speech or more), or "
            f"pass your own script with --script-file.")

    # real speech runs in long sentences; a short runs in short beats. Split each
    # sentence at its own punctuation and let the 4-24 word window judge the clauses:
    # that bridges the two without loosening the window.
    def split_clauses(items):
        out = []
        for it in items:
            parts = [q.strip() for q in re.split(r"[،؛:]+", it["t"]) if q.strip()]
            if len(parts) <= 1:
                out.append(dict(it))
                continue
            total = sum(len(q.split()) for q in parts) or 1
            span = max(0.01, it["end"] - it["start"])
            acc = 0
            for q in parts:
                w = len(q.split())
                a = it["start"] + span * acc / total
                acc += w
                b = it["start"] + span * acc / total
                if re.match(r"^(و|بس|لكن|ثم|أو|ف)\s", q) and w < 5:
                    continue
                out.append({"t": q, "start": a, "end": b})
        return out

    clauses = split_clauses(sents)

    def digit(text):
        return any(ch.isdigit() for ch in (text if isinstance(text, str) else text["t"]))

    # a number in the hook makes it stronger, but it is a tie-break, not a gate: most
    # real videos carry no figure, and refusing them was the tool's own defect
    cands = [x for x in clauses if digit(x["t"])] or clauses
    # the hook has to come from the opening of the video, or the body ends up with
    # nothing after it: pick from the first third, then prefer the shortest line there
    opening = clauses[:max(3, len(clauses) // 3)]
    pool = [x for x in cands if any(x is o for o in opening)] or opening or cands
    short = [x for x in pool if len(x["t"].split()) <= 9]
    hook_src = min(short or pool, key=lambda x: len(x["t"].split()))
    words = hook_src["t"].split()
    if len(words) > 9:
        # cut at the last sentence-final punctuation inside the first nine words, so the
        # hook is one whole claim instead of a window running into the next sentence
        idx = next((i for i, w in enumerate(words) if any(ch.isdigit() for ch in w)), None)
        if idx is None:
            words = words[:9]
        else:
            words = words[max(0, idx - 5):idx + 4][:9]
    cut = 3 if len(words) > 5 else 2
    hook = " ".join(words[:cut]) + ".. " + " ".join(words[cut:])
    hook = hook.strip(" .،,")

    after = [x for x in clauses if x["start"] >= hook_src["start"]]
    clip = next((x for x in after if x is not hook_src and len(x["t"].split()) >= 6), None)
    body_pool = [x for x in after if x is not hook_src and x is not clip
                 and 4 <= len(x["t"].split()) <= 24]
    opinion = clauses[-1] if clauses[-1] is not hook_src else (clauses[-2] if len(clauses) > 1 else None)
    body = [x for x in body_pool if opinion is None or x is not opinion]
    need = max(1, n_beats - 3)
    if len(body) < need:
        # auto-captions on longer videos often lack punctuation and run > 24 words;
        # slice long items into ~12-word chunks so they still map to real timestamps
        chunked = []
        for it in (x for x in after if x is not hook_src and x is not clip and (opinion is None or x is not opinion)):
            ws = it["t"].split()
            if len(ws) <= 24:
                if len(ws) >= 4:
                    chunked.append(it)
                continue
            span = max(0.01, it["end"] - it["start"])
            step = 12
            for k in range(0, len(ws), step):
                part = ws[k:k + step]
                if len(part) < 4:
                    continue
                chunked.append({
                    "t": " ".join(part),
                    "start": it["start"] + span * k / len(ws),
                    "end": it["start"] + span * min(len(ws), k + step) / len(ws),
                })
        body = chunked
    if len(body) < need:
        # final fallback: allow sentences before hook_src too (except hook/clip/opinion)
        body = [x for x in clauses if x is not hook_src and x is not clip
                and (opinion is None or x is not opinion) and len(x["t"].split()) >= 4]
    if len(body) < need:
        raise RuntimeError(f"only {len(body)} usable sentences after the hook; an "
                           f"extractive script needs {need} more")
    # the body carries the substance: a sentence with a figure or a name outranks a
    # fragment, and among equals the longer one says more
    names = ("ايمن", "فرح", "ياسين", "المستثمر", "الشركه", "الموديل", "العرض")
    def weight(x):
        t = x["t"]
        return (2 * any(ch.isdigit() for ch in t)
                + 2 * any(n in t for n in names)
                + min(15, len(t.split())) / 15.0)
    keep = sorted(sorted(body, key=weight, reverse=True)[:need], key=lambda x: x["start"])
    body = keep
    beats = [{"say": hook, "role": "hook", "visual": "card"}]
    if clip:
        beats.append({"say": clip["t"].strip(" .،,"), "role": "clip", "visual": "card"})
    for x in body[:need]:
        beats.append({"say": x["t"].strip(" .،,"), "role": "analysis", "visual": "card"})
    if opinion is not None:
        beats.append({"say": opinion["t"].strip(" .،,"), "role": "opinion", "visual": "card"})
    log(f"extractive script: {len(beats)} beats, every one a verbatim slice of the source; "
        f"hook carries the figure from {hook_src['start']:.1f}s")
    for b in beats:
        log(f"  {b['role']}: {b['say'][:70]}")
    return beats


def _norm_tokens(text):
    import re
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    text = re.sub(r"[^\w\s%]", " ", text)
    return [w for w in text.split() if len(w) > 1]


def align_beats(beats, segs, fallback):
    """One cut per beat, placed where the source says that beat's words."""
    if not segs:
        log("no timed transcript: cuts stay spread over the source")
        return fallback
    starts, misses = [], 0
    floor = 0.0
    for i, b in enumerate(beats):
        bt = set(_norm_tokens(b["say"]))
        best, best_score = None, 0.0
        for j, seg in enumerate(segs):
            st = set(_norm_tokens(seg.get("t", "")))
            if not st or not bt:
                continue
            score = len(bt & st) / max(1, min(len(bt), len(st)))
            # the cuts run forward, in the order the beats are spoken: a match that sits
            # before the previous cut would make the picture jump backwards
            if float(seg.get("start", 0)) + 1.0 < floor:
                score -= 0.5
            if score > best_score:
                best, best_score = j, score
        if best is None or best_score < 0.25:
            misses += 1
            starts.append(None)
            continue
        t = max(floor, float(segs[best]["start"]) - 0.4)
        floor = t + 2.0
        starts.append(round(t, 2))
        log(f"beat {i} aligned to the source at {t:.1f}s "
            f"(word match {best_score:.2f}: {segs[best]['t'][:40]!r})")
    if misses:
        log(f"{misses} beat(s) had no matching source moment and keep the spread cut")
    out = []
    run = 0.0
    for i, t in enumerate(starts):
        cand = t if t is not None else fallback[min(i, len(fallback) - 1)]
        cand = max(cand, run)          # never jump backwards, even on a spread fallback
        run = cand + 2.0
        out.append(round(cand, 2))
    return out


PROXY_HOSTS = [h for h in os.environ.get("YT2SHORT_PROXY", "").split(",") if h] or [
    "yt.chocolatemoo53.com",
]


def _proxy_get(path, timeout=45, tries=3):
    """GET through the public instance, retrying what is worth retrying.

    Measured 22 Dec: the instance answers 200 from a normal network and 403 from a hosting
    IP, and a 403 does not clear on a retry. A 429 or a 5xx does, so those are retried and
    a refusal is not - retrying a refusal only makes the client wait longer for the same
    answer."""
    last = None
    for attempt in range(tries):
        for host in PROXY_HOSTS:
            try:
                return http_get(f"https://{host}{path}",
                                headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
            except urllib.error.HTTPError as e:
                last = e
                log(f"proxy {host}: HTTP {e.code}")
            except Exception as e:
                last = e
                log(f"proxy {host}: {type(e).__name__} {str(e)[:60]}")
        if attempt + 1 < tries:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"no proxy instance answered ({last})")


def _proxy_local_download(vid, itag, path, timeout=900):
    """Fetch the media through the instance itself instead of the signed googlevideo URL.

    googlevideo signs a URL for the requester's IP; when the fetch is refused the instance's
    own tunnel (local=true) is the second route, because those bytes leave from its address,
    not ours."""
    last = None
    for host in PROXY_HOSTS:
        url = f"https://{host}/latest_version?id={vid}&itag={itag}&local=true"
        try:
            _download_to(url, path, timeout=timeout)
            log(f"proxy: media came through the instance tunnel ({host}, itag {itag})")
            return True
        except Exception as e:
            last = e
            log(f"proxy tunnel {host}: {str(e)[:80]}")
    log(f"proxy: the instance tunnel refused too ({last})")
    return False


def video_id_of(url):
    m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})", url or "")
    return m.group(1) if m else None


def _strip_vtt_header(raw):
    out = []
    for line in raw.splitlines():
        low = line.strip().lower()
        if low.startswith(("webvtt", "kind:", "language:", "note", "x-timedtext")):
            continue
        out.append(line)
    return "\n".join(out)


def proxy_ingest(url, workdir):
    """Transcript + title through a public proxy instance (Invidious).

    A server-side proxy fetches from YouTube on its own IP, so this works from a
    machine YouTube blocks - which is every server we have tried.
    """
    vid = video_id_of(url)
    if not vid:
        raise RuntimeError("not a YouTube link")
    meta = json.loads(_proxy_get(f"/api/v1/videos/{vid}").decode("utf-8", "ignore"))
    title = meta.get("title")
    tracks = json.loads(_proxy_get(f"/api/v1/captions/{vid}").decode("utf-8", "ignore")).get("captions", [])
    if not tracks:
        raise RuntimeError("this video has no captions on the proxy")
    def rank(t):
        code = (t.get("languageCode") or "")
        auto = "auto" in (t.get("label") or "").lower()
        return (0 if code.startswith("ar") and not auto else 1 if code.startswith("en") and not auto
                else 2 if code.startswith("ar") else 3)
    tracks.sort(key=rank)
    raw = _proxy_get(tracks[0]["url"]).decode("utf-8", "ignore")
    text = parse_vtt(_strip_vtt_header(raw)) if "WEBVTT" in raw[:60] else parse_json3(raw)
    log(f"proxy: {title!r}, captions {tracks[0].get('languageCode')}, {len(text.split())} words")
    return title, clean_transcript(text), meta


def proxy_source_url(url, max_height=720):
    """A direct media URL for the source video, so ffmpeg can cut from it without
    downloading the whole file first."""
    vid = video_id_of(url)
    if not vid:
        raise RuntimeError("not a YouTube link")
    meta = json.loads(_proxy_get(f"/api/v1/videos/{vid}").decode("utf-8", "ignore"))
    af = meta.get("adaptiveFormats") or []

    def _h(f):
        h = f.get("height")
        if h:
            return int(h)
        m = re.search(r"x(\d+)", f.get("resolution") or "")
        return int(m.group(1)) if m else None

    vids = [f for f in af if (f.get("type") or "").startswith("video/mp4")]
    if not vids:
        raise RuntimeError("no video format on the proxy")
    small = [f for f in vids if (_h(f) or 9999) <= max_height] or vids
    small.sort(key=lambda f: (_h(f) or 0), reverse=True)
    log(f"proxy: cutting from the remote stream ({_h(small[0])}p), no download")
    return small[0]["url"]


def proxy_download(url, workdir, max_height=1080):
    """The source video itself, through the proxy's signed media URLs."""
    vid = video_id_of(url)
    if not vid:
        raise RuntimeError("not a YouTube link")
    meta = json.loads(_proxy_get(f"/api/v1/videos/{vid}").decode("utf-8", "ignore"))
    af = meta.get("adaptiveFormats") or []

    def _h(f):
        h = f.get("height")
        if h:
            return int(h)
        res = (f.get("resolution") or "").strip()
        m = re.search(r"x(\d+)", res)          # 1920x1080
        if m:
            return int(m.group(1))
        m = re.match(r"(\d+)p?$", res)          # "1080p" - this proxy's own format
        return int(m.group(1)) if m else None

    vids = [f for f in af if (f.get("type") or "").startswith("video/mp4")]
    # prefer the highest quality up to 1080: a 144p stream upscaled to 1080x1920 is soft
    # everywhere and fails the frame gate, which is what a 256x144 download did tonight
    small = [f for f in vids if (_h(f) or 9999) <= max(1080, max_height)]
    pool = small or vids
    pool.sort(key=lambda f: (_h(f) or 0), reverse=True)
    vids = pool
    auds = [f for f in af if (f.get("type") or "").startswith("audio/mp4")]
    auds.sort(key=lambda f: f.get("bitrate") or 0, reverse=True)
    if not vids:
        raise RuntimeError("no video format on the proxy")
    out = workdir / "source.mp4"
    if out.exists() and out.stat().st_size > 100000:
        try:
            if ffprobe_duration(out) > 1:
                return out
        except Exception:
            out.unlink(missing_ok=True)
    vtmp = workdir / "src_v.part.mp4"
    try:
        _download_to(vids[0]["url"], vtmp)
    except Exception as e:
        log(f"proxy: direct media fetch refused ({str(e)[:80]}), trying the instance tunnel")
        if not _proxy_local_download(vid, vids[0].get("itag"), vtmp):
            raise
    if auds:
        atmp = workdir / "src_a.part.m4a"
        _download_to(auds[0]["url"], atmp)
        run(["ffmpeg", "-y", "-v", "error", "-i", str(vtmp), "-i", str(atmp),
             "-c", "copy", "-movflags", "+faststart", str(out)])
        vtmp.unlink(missing_ok=True)
        atmp.unlink(missing_ok=True)
    else:
        vtmp.rename(out)
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=height", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout.strip()
        got_h = int(probe or 0)
    except Exception:
        got_h = 0
    want_h = _h(vids[0]) or 0
    log(f"proxy: downloaded source {out.stat().st_size / 1e6:.1f} MB at {got_h}p "
        f"(asked for {want_h}p)")
    if want_h and got_h and got_h < min(want_h, 480):
        raise RuntimeError(f"the proxy served {got_h}p for a {want_h}p request; a source this "
                           f"soft cannot carry a 1080x1920 short")
    return out


def _download_to(url, path, timeout=900, chunk=4 * 1024 * 1024):
    """Download in Range chunks. Measured on 19 Dec: a plain GET throttles to about
    10 KB/s, the same file in 4 MB ranges runs at about 20 MB/s."""
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"),
        "Referer": "https://www.youtube.com/",
        "Origin": "https://www.youtube.com",
        "Accept": "*/*",
    }
    total = None
    with open(path, "wb") as fh:
        start = 0
        while True:
            h = dict(headers)
            h["Range"] = f"bytes={start}-{start + chunk - 1}"
            req = urllib.request.Request(url, headers=h)
            data = None
            partial = False
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        cr = r.headers.get("Content-Range") or ""
                        # a server that ignores Range answers 200 with the whole body and no
                        # Content-Range. Treating that as a range would append the same bytes
                        # again on the next pass, and again, until the file was a multiple of
                        # the source. Only 206 with a Content-Range is a real partial answer.
                        partial = (getattr(r, "status", 200) == 206) and bool(cr)
                        if total is None:
                            m = re.search(r"/(\d+)", cr)
                            total = int(m.group(1)) if m else None
                        data = r.read()
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))
            if not data:
                break
            fh.write(data)
            start += len(data)
            if not partial:
                break
            if total is not None and start >= total:
                break
            if len(data) < chunk and total is None:
                break
    if not path.exists() or path.stat().st_size < 50000:
        raise RuntimeError("proxy media download came back empty")
    return path


def ingest_ytdlp(url, workdir):
    """Transcript + title straight from YouTube. Works on a normal connection."""
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp not installed")
    tmpl = str(workdir / "%(id)s.%(ext)s")
    cmd = ["yt-dlp", "--no-warnings", "--skip-download",
           "--write-auto-subs", "--write-subs",
           "--sub-langs", "ar.*,ar,en.*,en", "--sub-format", "json3/vtt",
           "--print-json", "-o", tmpl] + cookie_args() + [url]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    meta = {}
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                pass
    subs = sorted(list(workdir.glob("*.json3")) + list(workdir.glob("*.vtt")),
                  key=lambda f: (0 if "ar" in f.name else 1))
    if not subs:
        raise RuntimeError((p.stderr or "no captions found").strip()[-600:])
    raw = subs[0].read_text(encoding="utf-8", errors="ignore")
    text = parse_json3(raw) if subs[0].suffix == ".json3" else parse_vtt(raw)
    return meta.get("title"), clean_transcript(text)


def ingest_watch_page(url):
    """Fallback: read the watch page and its caption track directly."""
    html = http_get(url, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"),
        "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
    }).decode("utf-8", errors="ignore")
    m = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;\s*(?:var|</script>)", html, re.S)
    if not m:
        raise RuntimeError("watch page returned no player response (blocked or consent page)")
    pr = json.loads(m.group(1))
    title = pr.get("videoDetails", {}).get("title")
    tracks = pr.get("captions", {}).get("playerCaptionsTracklistRenderer", {}).get("captionTracks", [])
    if not tracks:
        raise RuntimeError("this video has no caption track")
    tracks.sort(key=lambda t: 0 if t.get("languageCode", "").startswith("ar") else 1)
    cap = http_get(tracks[0]["baseUrl"] + "&fmt=json3").decode("utf-8", errors="ignore")
    return title, clean_transcript(parse_json3(cap))


# ------------------------------------------------------------------ script
SCRIPT_PROMPT = """You write short vertical video scripts in IRAQI Arabic, simplified formal
(فصحى مبسطة), for a client who critiques a business, a pitch or a project on camera. The style
is Ahmed Al-Kathiri's: the idea starts immediately, then the evidence, then a critical opinion.

SOURCE TITLE: {title}
SOURCE TRANSCRIPT:
{transcript}

The structure, in this exact order:

1. ROLE "hook" - THE FIRST THREE SECONDS. A problem, a shocking number, or a curiosity
   question, taken from the source's own facts. A figure from the source is better than a
   tease. IT MUST CONTAIN A NUMBER OR END IN A QUESTION MARK.
   It must NEVER open with a greeting or a preamble: no "السلام عليكم", no "أهلاً بكم",
   no "اليوم راح نتكلم عن", no "في هذا الفيديو". A greeting is the one thing he named.
   His own two examples of a good hook:
   "هذا الشخص دخل يطلب مليون دولار... وخرج بخطأ واحد كلفه الصفقة!"
   "شوف كيف ذكاء المستثمر أنقذه من فخ بهذا العرض"
   FIVE TO SEVEN WORDS in two parts: a first clause of THREE OR FOUR WORDS, then a break
   written as "..", then the rest. The first clause is what has to land inside three seconds.

2. ROLE "clip" - ONE sentence said over a short piece of the ORIGINAL VIDEO, putting the
   viewer in the picture fast: the project, the valuation, the profits, the claim. After this
   beat the picture STOPS and the analysis begins, so this sentence hands over to the critique.

3. ROLE "analysis" - {beats} beats, the body of the short. One idea per beat, 8 to 15 words,
   concrete numbers, names and consequences, each one a step in the critique: what the pitch
   claimed, what the numbers actually say, what was missed, what it costs.

4. ROLE "opinion" - the last beat. His words: explain your critical analytical opinion. A
   compressed judgement that carries a number or a hard consequence, then one takeaway the
   viewer can repeat. It must sound like a judgement, not a summary. No sign-off, no
   "استودعتكم الله", no "شكراً للمتابعة".

Register: write in simplified formal Arabic with a natural Iraqi tone (لغة عربية عراقية
فصحى مبسطة) — clear, direct, and easy for any Arab viewer to understand while still
sounding genuinely Iraqi in rhythm and word choice. Avoid stiff news-anchor phrasing,
heavy obscure slang, and Egyptian phrasing (خالص، أوي، إزاي، بتاع، عشان).
Keep the script concise and punchy for a {target}-second vertical short. Every beat also
gets a short English visual prompt (photorealistic vertical scene, no text/watermark).

Reply with JSON only, exactly this shape:
{{"title": "short Arabic title", "beats": [{{"say": "الجملة", "role": "hook", "visual": "english image prompt"}}]}}"""


# Gemini model names rot without notice: on 2026-12-19 the API answered 404 for
# gemini-2.0-flash and gemini-2.5-flash and named gemini-3.5-flash-lite as the replacement.
# (name, last confirmed working). Update the date when a call answers.
GEMINI_MODELS = [
    ("gemini-3.5-flash-lite", "2026-12-19"),   # answered a real script request
    ("gemini-3.8-flash", "2026-12-19"),        # listed as current, not yet answered
    ("gemini-flash-latest", "never called"),
]

_LAST_GEMINI = 0.0
GEMINI_MIN_GAP = 4.5      # seconds between calls: 15/minute is the lite free-tier ceiling


def llm_text(prompt):
    """One text completion. Uses whatever provider is configured, else the keyless one."""
    base = os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        url = (base or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        body = {"model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}], "temperature": 0.8}
        _extra = os.environ.get("YT2SHORT_LLM_EXTRA")
        if _extra:
            try:
                body.update(json.loads(_extra))
            except Exception as e:
                log(f"YT2SHORT_LLM_EXTRA ignored ({str(e)[:60]})")
        d = json.loads(http_post(url, body, {"Authorization": f"Bearer {key}"}))
        return d["choices"][0]["message"]["content"]

    gkey = os.environ.get("GEMINI_API_KEY")
    if gkey:
        # model names go stale without notice: on 19 Dec the API answered 404 for both
        # gemini-2.0-flash ("no longer available") and gemini-2.5-flash ("no longer
        # available to new users"), and named gemini-3.5-flash-lite as the replacement.
        # So never hard-code one name: try the list and log which one answered.
        # (name, last confirmed working). Update the date when you call it and it answers;
        # a stale date is the signal to try the next name rather than trust this one.
        names = [(os.environ["GEMINI_MODEL"], "from the environment")] \
            if os.environ.get("GEMINI_MODEL") else list(GEMINI_MODELS)
        last = None
        global _LAST_GEMINI
        for model, confirmed in names:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
                   f":generateContent?key={gkey}")
            body = {"contents": [{"parts": [{"text": prompt}]}]}
            # the free tier is rate limited per minute (about 15 calls for a lite model),
            # so calls are spaced and a 429 is waited out rather than treated as the end
            for attempt in range(5):
                gap = time.time() - _LAST_GEMINI
                if gap < GEMINI_MIN_GAP:
                    time.sleep(GEMINI_MIN_GAP - gap)
                try:
                    _LAST_GEMINI = time.time()
                    d = json.loads(http_post(url, body, {}, timeout=180))
                    log(f"script model: {model} (last confirmed working: {confirmed})")
                    return d["candidates"][0]["content"]["parts"][0]["text"]
                except urllib.error.HTTPError as e:
                    detail = ""
                    try:
                        detail = e.read().decode("utf-8", "ignore")
                    except Exception:
                        pass
                    if e.code == 429:
                        wait = 20
                        m2 = re.search(r"retry(?:Delay)?[^0-9]{0,20}(\d+)", detail, re.I)
                        if m2:
                            wait = min(90, int(m2.group(1)) + 2)
                        log(f"gemini {model}: 429, waiting {wait}s before retrying")
                        time.sleep(wait)
                        continue
                    last = e
                    log(f"gemini {model} failed ({detail[:70] or str(e)[:70]})")
                    break
                except Exception as e:
                    last = e
                    log(f"gemini {model} failed ({str(e)[:70]}), trying the next name")
                    break
        raise RuntimeError(f"gemini unavailable: {last}")

    groq = os.environ.get("GROQ_API_KEY")
    if groq:
        url = "https://api.groq.com/openai/v1/chat/completions"
        body = {"model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
                "messages": [{"role": "user", "content": prompt}], "temperature": 0.8}
        d = json.loads(http_post(url, body, {"Authorization": f"Bearer {groq}"}))
        return d["choices"][0]["message"]["content"]

    # keyless public endpoint: one reply per ~45 s per network, so wait and retry
    url = "https://text.pollinations.ai/openai"
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.8}
    # the keyless endpoint rejects an empty or retired model alias, and it retires them
    # without notice, so try the names we know it serves before giving up
    # measured 19 Dec: every named alias now fails ("invalid model or alias") while the
    # endpoint answers fine with NO model field at all, so the unnamed route comes first
    models = [os.environ["POLLINATIONS_MODEL"]] if os.environ.get("POLLINATIONS_MODEL") \
        else ["openai-fast", "openai", None]
    last = None
    for attempt in range(6):
        model = models[attempt % len(models)]
        if model:
            body["model"] = model
        else:
            body.pop("model", None)
        try:
            raw = http_post(url, body, {}, timeout=180).decode("utf-8", errors="ignore")
            text = _reply_text(raw)
            if text.strip() and not text.lower().startswith("free limit"):
                return text
            last = text[:200]
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            last = detail[:200]
            if "invalid model" in detail.lower() or e.code in (400, 404):
                if attempt + 1 < len(models):
                    log(f"script model {model!r} rejected (HTTP {e.code}), trying next")
                    continue
                raise SystemExit(
                    "yt2short: the script provider rejected the request outright "
                    f"(HTTP {e.code}: {detail[:120]}). Nothing was rendered. Retrying "
                    "cannot fix a rejected model or key, so the run stops here. Pass "
                    "--script-file with a script you already have, or fix the provider.")
            if e.code in (401, 403):
                # a rejected key never becomes a good one by waiting: the
                # six 50-second retries this used to do were five minutes of silence
                raise SystemExit(
                    "yt2short: the script provider rejected the request outright "
                    f"(HTTP {e.code}: {detail[:120]}). Nothing was rendered. Retrying "
                    "cannot fix a rejected model or key, so the run stops here. Pass "
                    "--script-file with a script you already have, or fix the provider.")
            m = re.search(r"(?:wait|after)\s+(\d+)\s*s", detail, re.I)
            if m and e.code in (402, 429):
                wait = min(60, int(m.group(1)) + 3)
                log(f"script provider rate limited, waiting {wait}s")
                time.sleep(wait)
                continue
        except Exception as e:
            last = str(e)
        log(f"script provider busy ({str(last)[:90]}), waiting 50s")
        time.sleep(50)
    raise RuntimeError(f"script provider unavailable: {last}")


def _reply_text(raw):
    """The assistant text out of whatever shape the provider answered with.

    The keyless endpoint used to answer with plain text and now answers with an
    OpenAI-style envelope, {"choices": [{"message": {"content": "..."}}]}. Returning
    the envelope put raw JSON where the script should be: it parsed as no script, it was
    accepted as a hook (a JSON blob has few spaces, so it passed the word count), and it
    would have been read aloud by the voice.
    """
    text = (raw or "").strip()
    if not text.startswith("{"):
        return raw
    try:
        data = json.loads(text)
    except Exception:
        return raw
    if not isinstance(data, dict):
        return raw
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str) \
                and message["content"].strip():
            return message["content"]
    for key in ("content", "text", "response"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return raw


DIGEST_BUDGET = 1000        # measured: the keyless endpoint accepts ~1.2k chars and rejects ~1.9k
                            # above that it fails with a bogus "invalid model" error


def condense(transcript, workdir, budget=DIGEST_BUDGET):
    """Digest a long transcript in chunks before the script is written.

    Not a nicety: the free text endpoint refuses long prompts, so a 1,700-word transcript
    has to be summarised in pieces. Each piece is cached, so a re-run resumes instead of
    paying the 45-second free-tier wait all over again.
    """
    chunks, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", transcript):
        if len(cur) + len(sent) + 1 > budget and cur:
            chunks.append(cur)
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        chunks.append(cur)
    log(f"transcript is {len(transcript)} characters; digesting it in {len(chunks)} chunks "
        f"(the free text endpoint rejects long prompts)")
    out = []
    for i, ch in enumerate(chunks):
        # the cache key is the transcript, not the position: a different video in the same
        # workdir must not pick up the previous video's summaries
        stamp = hashlib.md5(transcript.encode("utf-8")).hexdigest()[:8]
        f = workdir / f"digest_{stamp}_{i:02d}.txt"
        if f.exists() and f.stat().st_size > 20:
            out.append(f.read_text(encoding="utf-8").strip())
            continue
        prompt = ("لخص هذا الجزء من نص فيديو في جملتين عربيتين قصيرتين، واحفظ كل رقم أو اسم "
                  "أو ادعاء مهم كما هو:\n\n" + ch)
        try:
            d = llm_text(prompt).strip()
        except (Exception, SystemExit) as e:
            log(f"digest chunk {i + 1} failed ({str(e)[:60]}), keeping its raw text")
            d = ch[:300]
        f.write_text(d, encoding="utf-8")
        out.append(d)
        log(f"digest {i + 1}/{len(chunks)}: {len(d)} chars")
    return " ".join(out)


def script_sources(transcript, workdir, has_key):
    """(what the script writer reads, what the fact check reads).

    The digest is a workaround for the keyless endpoint's prompt limit, not a
    summarisation step: with an API key the writer gets the whole transcript. The
    checker gets the whole transcript either way - it decides whether a beat is
    supported, and a summary can drop the very claim it is asked to verify, which
    makes it delete true beats and keep unsupported ones.
    """
    if has_key or len(transcript) <= DIGEST_BUDGET + 400:
        return transcript, transcript
    try:
        return condense(transcript, workdir), transcript
    except (Exception, SystemExit) as e:
        # The digest is an optimisation, never a gate. A free text service that answers
        # 400 to a chunk used to end the whole run before the script step ever ran, so a
        # long video could not be made at all on a night the provider was unhappy. Keep
        # the full transcript and let this step decide: if the provider still refuses,
        # the caller builds the extractive script from the source's own sentences.
        log(f"digest failed ({str(e)[:120]}); keeping the full transcript")
        return transcript, transcript


def extract_json(text):
    start = text.find("{")
    if start < 0:
        raise RuntimeError(f"no JSON in model reply: {text[:300]}")
    try:
        obj, _end = json.JSONDecoder().raw_decode(text[start:])
        return obj
    except Exception:
        end = text.rfind("}")
        if end <= start:
            raise RuntimeError(f"no JSON in model reply: {text[:300]}")
        return json.loads(text[start:end + 1])


# The hook must land inside the first three seconds and open INSIDE the idea.
# This is a literal list on purpose: a rule a writer can argue with is not a check.
# Add every new greeting or preamble the model produces to this list.
BANNED_OPENERS = (
    "السلام عليكم", "سلام عليكم", "السلام عليكم ورحمة الله", "وعليكم السلام",
    "أهلا", "أهلاً", "اهلا", "أهلا بكم", "أهلاً بكم", "اهلا بيكم", "أهلا وسهلا",
    "مرحبا", "مرحباً", "مرحبا بكم", "مرحباً بكم", "حياكم", "حياكم الله", "حياكم الله",
    "صباح الخير", "مساء الخير", "صباح النور", "مساء النور",
    "اليوم", "اليوم راح", "اليوم رح", "اليوم سنتحدث", "اليوم راح نتكلم", "اليوم رح نتكلم",
    "في هذا الفيديو", "في الفيديو", "في هذا المقطع", "في المقطع", "في الحلقة",
    "هذا الفيديو", "هذا المقطع", "هنتكلم", "سنتكلم", "راح نتكلم", "رح نتكلم", "نتكلم عن",
    "خلونا نتكلم", "خلينا نتكلم", "نبدأ", "نبدا", "موضوعنا اليوم", "حديثنا اليوم",
    "أهلاً بكم في", "اهلا بكم في", "شكراً", "شكرا", "قبل ما نبدأ", "قبل لا نبدأ",
    "اسمي", "أنا", "انا اليوم", "كما تعرفون", "كما تعلمون", "طبعاً", "طبعا",
)


def hook_ok(say):
    """The opening beat must start inside the idea: no greeting, no preamble."""
    t = (say or "").strip()
    if t.startswith("{") or t.startswith("["):
        # a model reply that arrived as raw JSON is not a hook. It used to pass here:
        # a compact JSON envelope contains almost no spaces, so it fitted the word cap.
        return False
    if len(t.split()) < 3:
        return False
    for g in BANNED_OPENERS:
        if t.startswith(g):
            return False
    return True


# --- the four script rules, as a gate ------------------------------------------------
ROLES = ("hook", "clip", "analysis", "opinion")
# The hook has to grab inside the first three seconds. Read literally as "the whole
# sentence ends by 0:03" that would forbid the client's own examples (twelve words), so
# the gate enforces what is measurable: the hook starts on the first frame (no lead-in
# silence) and is one short breath, not a paragraph. Six seconds of speech is the cap.
HOOK_MAX_SEC = 7.0      # the whole hook, one short breath; 9 words measured 6.5s on 19 Dec
HOOK_CLAUSE_MAX = 3.0   # the FIRST CLAUSE has to land inside three seconds
HOOK_START_MAX = 0.5    # and speech starts on the first frame, no lead-in
HOOK_CLAUSE_WORDS = 4  # the hook is two parts: a 3-4 word first clause, then the turn
HOOK_MAX_WORDS = 9      # nine words measured 6.5s of speech on 19 Dec; the repair prompt
                        # already asked for nine, so the check now matches it
                        # measured 6.4 s and was refused there; 9 words measures about 5.8 s)
                        # told to try again before the voice step ever runs


def hook_clause_end(bounds, total):
    """When the hook's first clause finishes, in seconds from the start of the beat.

    A clause ends at the first real pause in the voice, or at the first punctuation
    mark - whichever comes first. Measured on the synthesised audio's word bounds, so
    it is the spoken timing, not a word count.
    """
    if not bounds:
        return total

    def unpack(b):
        if isinstance(b, dict):                 # edge-tts WordBoundary: {"t", "d", "w"}
            return float(b.get("t", 0.0)), float(b.get("d", 0.0)), str(b.get("w", ""))
        return float(b[0]), float(b[1]), str(b[2])

    end = 0.0
    prev_end = None
    for b in bounds:
        ws, wd, wtext = unpack(b)
        if prev_end is not None and ws - prev_end > 0.28:
            return end
        end = ws + wd
        if wtext.strip().endswith((".", "؟", "!", "..", "،")):
            return end
        prev_end = end
    return end


def clause_from_audio(path, total, say):
    """Measure the hook's first clause on the audio itself when the voice engine gives
    no word timings: transcribe with word stamps and cut at the first real pause."""
    try:
        from faster_whisper import WhisperModel
        m = WhisperModel("small", device="cpu", compute_type="int8")
        segs, _info = m.transcribe(str(path), language="ar", vad_filter=False,
                                   word_timestamps=True)
        words = [w for sg in segs for w in (sg.words or [])]
        # the writer's own punctuation says where the first clause ends, so take that
        # many words off the alignment rather than guessing at a pause the voice may
        # not have left (a ".." is often spoken straight through)
        head = say
        for mark in (".", "؟", "!", "..", "،"):
            i = say.find(mark)
            if i > 0:
                head = say[:i]
                break
        want = len([w for w in head.split() if w.strip()])
        if words and 0 < want <= len(words):
            return float(words[want - 1].end)
        end, prev = 0.0, None
        for w in words:
            if prev is not None and w.start - prev > 0.28:
                return end
            end, prev = w.end, w.end
        if end:
            return end
    except Exception as e:
        log(f"clause measurement fell back to an estimate ({str(e)[:60]})")
    # last resort: the share of the text before the first punctuation mark
    head = say
    for mark in (".", "؟", "!", "..", "،"):
        i = say.find(mark)
        if i > 0:
            head = say[:i]
            break
    share = len(head) / max(1, len(say))
    return total * min(1.0, share + 0.05)


def hook_clause_words(say):
    """Words in the hook before its first punctuation mark."""
    t = (say or "").strip()
    for mark in (".", "؟", "!", "..", "،"):
        i = t.find(mark)
        if i > 0:
            t = t[:i]
            break
    return len([w for w in t.split() if w])


def hook_supported(hook, transcript):
    """Is every claim in the hook traceable to the source?

    A hook may compress, reorder and sharpen what the source says. It may not add a
    consequence, a contrast or a verdict the source never makes - "the source says a
    phone can look cinematic with cheap gear" became "you are wasting money", which is a
    different claim and the client would be the one defending it.
    """
    ask = ("Read the transcript and the hook. Does the transcript state, or directly "
           "imply, every claim the hook makes?\n"
           "A hook may compress, reorder and sharpen. It may NOT add a consequence, a "
           "contrast, a number or a verdict the transcript does not make.\n"
           "An implied premise is allowed ONLY if you can quote the sentence that carries "
           "it. No quote means not supported.\n"
           "Answer with JSON only: {\"supported\": true|false, \"evidence\": \"the "
           "sentence copied from the transcript, or empty\", \"why\": \"one short "
           "sentence if not supported\"}\n\n"
           f"TRANSCRIPT:\n{transcript[:3500]}\n\nHOOK:\n{hook}")
    try:
        d = extract_json(llm_text(ask))
        if not isinstance(d, dict) or "supported" not in d:
            # a reply with no verdict is not a pass, and not a silent "" either: the log
            # used to read "NOT supported ()" with no reason at all
            log("hook traceability check carried no verdict: treated as unsupported")
            return False, "the checker's reply carried no verdict"
        ev = (d.get("evidence") or "").strip()
        why = (d.get("why") or "").strip()
        ok = bool(d.get("supported")) and len(ev.split()) >= 4
        if ok:
            # the quote has to be really in the transcript, not invented by the checker
            words = " ".join(ev.split()).lower()
            if words not in " ".join(transcript.split()).lower():
                ok = False
                why = f"the checker's quote is not in the source: {ev[:80]!r}"
        log(f"hook traceability: {'supported' if ok else 'NOT supported'}"
            + (f" (quote: {ev[:70]!r})" if ok else f" ({why[:90]})"))
        return ok, why
    except Exception as e:
        # an unparseable verdict is not a pass: the hook was never checked, so it cannot
        # ship as verified
        log(f"hook traceability check failed ({str(e)[:60]}): treated as unsupported")
        return False, f"the checker's reply could not be read ({str(e)[:40]})"


def extractive_hook(transcript, beats, require_figure=False):
    """Last resort: a hook cut from the source's own words, compressed but never added to.

    A source must always yield a file, and the file must never be false, so when the
    writer cannot produce a traceable hook the hook is taken from the source itself.

    `require_figure` is the run's --hook-figure flag: when it is on, a hook with no
    figure is rejected here too. It used to be read from a name this function never
    had, so the NameError was caught by the except below and the model-written hook
    path could never run - every call fell straight to the mechanical fallback.
    """
    ask = ("من النص التالي، انسخ أول ادعاء جوهري يقوله المصدر وصغه هوك من تسع كلمات أو "
           "أقل: جزء أول من ثلاث أو أربع كلمات، بعده (..)، وبعده بقية الهوك. لا تضف أي "
           "نتيجة أو مقارنة أو رقم غير موجود. رد بالجملة فقط.\n\nالنص:\n"
           + transcript[:1500])
    try:
        h = (llm_text(ask) or "").strip().splitlines()[0].strip().strip('"').strip("«»")
        if require_figure and h and not any(c.isdigit() for c in h):
            log(f"extractive hook carries no figure: {h[:50]!r}")
            h = ""
        if (h and hook_ok(h) and len(h.split()) <= HOOK_MAX_WORDS
                and hook_clause_words(h) <= HOOK_CLAUSE_WORDS
                and hook_has_number_or_question(h)
                and _hook_words_in_source(h, transcript)):
            log(f"extractive hook: {h!r}")
            beats[0]["say"] = h
            return beats
    except Exception as e:
        log(f"extractive hook failed ({str(e)[:60]})")
    # mechanical fallback: the source's own opening words, nothing added
    words = [w for w in transcript.split() if w][:HOOK_MAX_WORDS]
    h = " ".join(words).strip(" .،")
    if h and hook_has_number_or_question(h):
        log(f"extractive hook, mechanically from the opening words: {h!r}")
        beats[0]["say"] = h
    else:
        # a nine-word mechanical slice is worse than a refusal: leave the hook alone and
        # let the gate refuse the source with a reason
        log("extractive hook found nothing with a number or a question: the source is refused")
    return beats


def _hook_words_in_source(hook, transcript):
    """Every content word of the hook must appear in the source."""
    src = " ".join(transcript.split()).lower()
    stop = {"في", "من", "على", "إلى", "الى", "عن", "مع", "هذا", "هذه", "اللي", "التي",
            "الذي", "ما", "لا", "بس", "لكن", "هو", "هي", "أن", "ان", "إن", "قد", "كل"}
    for w in hook.replace("..", " ").split():
        cw = _norm_word(w)
        if len(cw) < 3 or cw in stop:
            continue
        if cw not in src:
            return False
    return True


def fix_hook(beats, title="", why="", transcript="", require_figure=False):
    """The rest of the script is fine but the hook is too long: ask for a hook only.

    Cheaper and safer than rewriting the whole script, and it keeps the analysis the
    fact-check already approved.
    """
    # The caller decides whether a repair happened by comparing the hook it passed in
    # with the hook it gets back, so the input is never edited in place: mutating
    # beats[0]["say"] made that comparison compare a value with itself, so a repair
    # that worked was reported as "no repair" and the run died on the next line.
    out = [dict(b) for b in beats]
    if not out:
        return out
    ask = ("اكتب هوك واحد قصير بالعربية العراقية المبسطة لفيديو عنوانه: " + (title or "") +
           ("\nالمصدر يقول حرفياً: " + transcript[:1200] if transcript else "") +
           "\nالهوك لازم يكون مبنياً على شي يقوله المصدر فعلاً، بلا أي نتيجة أو مقارنة "
           "أو رقم مو موجود بالنص."
           "\nولازم يحتوي رقم أو ينتهي بسؤال بعلامة استفهام (؟)." +
           ("\nملاحظة: الهوك السابق ادّعى شيئاً لا يقوله المصدر: " + why if why else "") +
           "\nالهوك جزئين: جزء أول من ثلاث أو أربع كلمات، بعده نقطتين (..)، وبعده بقية الهوك."
           "\nالمجموع لا يزيد عن تسع كلمات. يبدأ بمشكلة أو رقم أو سؤال، وممنوع يبدأ بترحيب." +
           ("\nلازم يكون في الهوك رقم من المصدر نفسه مكتوب بالأرقام، مثل 9 مليون أو 10%."
            if require_figure else "") +
           "\nرد بالجملة فقط، بدون شرح ولا علامات اقتباس.")
    for _ in range(3):
        try:
            h = (llm_text(ask) or "").strip().splitlines()[0].strip().strip('"').strip("«»")
        except Exception as e:
            log(f"hook repair failed ({str(e)[:60]})")
            return out
        if (h and hook_ok(h) and len(h.split()) <= HOOK_MAX_WORDS
                and hook_clause_words(h) <= HOOK_CLAUSE_WORDS):
            log(f"hook repaired: {h!r}")
            out[0]["say"] = h
            return out
        log(f"repaired hook rejected ({len(h.split())} words): {h[:50]!r}")
    return out


NUMBER_WORDS = ("صفر", "واحد", "اثنين", "ثلاثة", "أربعة", "اربعة", "خمسة", "خمس", "ستة",
                "سبعة", "ثمانية", "تسعة", "عشرة", "عشر", "عشرين", "ثلاثين", "أربعين",
                "خمسين", "ستين", "سبعين", "ثمانين", "تسعين", "مية", "مئة", "مائة",
                "ألف", "الف", "ألفين", "مليون", "مليار", "نص", "نصف", "ضعف", "ثلث")


def hook_has_number_or_question(say):
    """Bilal's hook rule: a problem, a shocking number or a curiosity question.

    His own examples carry the source's figure, so a number counts as a digit, an Arabic
    number word, or a question mark."""
    t = (say or "").strip()
    if "؟" in t or "?" in t:
        return True
    if any(ch.isdigit() for ch in t):
        return True
    # Arabic glues prefixes onto the word (بخمس, والخمس), so match inside the tokens
    return any(nw in tok for tok in t.split() for nw in NUMBER_WORDS)


def check_structure(beats, require_figure=True):
    """Bilal's script rules. Returns a list of violations; empty means it passes.

    Every beat carries a role so the edit knows where the source clip goes:
    hook -> clip (a piece of the original, then it stops) -> analysis -> opinion.
    """
    out = []
    if not beats:
        return ["the script has no beats at all"]
    roles = [(b.get("role") or "").strip().lower() for b in beats]
    bare = [i + 1 for i, r in enumerate(roles) if r not in ROLES]
    if bare:
        return ["beat(s) " + ", ".join(map(str, bare)) + " carry no role; every beat must be "
                "tagged hook, clip, analysis or opinion"]
    if roles[0] != "hook":
        out.append(f"beat 1 is tagged '{roles[0]}'; the first beat has to be the hook")
    if roles.count("hook") > 1:
        out.append("more than one beat is tagged hook")
    if "clip" not in roles:
        out.append("no beat is tagged clip; the short has to show a piece of the source "
                   "and then stop it before the analysis")
    elif "analysis" in roles and roles.index("clip") > roles.index("analysis"):
        out.append("the clip beat comes after the first analysis beat; the source clip "
                   "has to come first and the analysis after it")
    if "analysis" not in roles:
        out.append("no beat is tagged analysis")
    if roles[-1] != "opinion":
        out.append(f"the last beat is tagged '{roles[-1]}'; the short has to end on the "
                   "presenter's own critical opinion")
    elif roles.index("opinion") != len(roles) - 1:
        out.append("an opinion beat appears before the end; the opinion is the last word")
    if not hook_ok(beats[0]["say"]):
        out.append(f"the hook opens with a greeting or a preamble: {beats[0]['say'][:60]!r}")
    if require_figure and not hook_has_number_or_question(beats[0]["say"]):
        out.append("the hook carries no number and asks no question; the client's rule is a "
                   "problem, a shocking number or a curiosity question")
    if "clip" in roles and roles.index("clip") != 1:
        out.append(f"the clip beat is beat {roles.index('clip') + 1}; it has to be beat 2, "
                   f"right after the hook")
    for role in ("clip", "opinion"):
        if roles.count(role) > 1:
            out.append(f"{roles.count(role)} beats are tagged {role}; there can only be one")
    seen = {}
    for i, b in enumerate(beats):
        t = " ".join(b["say"].split())
        if not t:
            out.append(f"beat {i + 1} has no words to say")
        elif t in seen:
            out.append(f"beat {i + 1} repeats beat {seen[t] + 1} word for word")
        else:
            seen[t] = i
    words = sum(len(b["say"].split()) for b in beats)
    if words < 30:
        out.append(f"the script is only {words} words, about {words / 1.4:.0f} seconds of "
                   f"speech; a short needs at least 30 words")
    if words > 140:
        out.append(f"the script is {words} words, about {words / 1.4:.0f} seconds of speech; "
                   f"the ceiling is 90 seconds, so 140 words")
    return out


def refuse_script(problems, where):
    lines = "\n".join(f"   {i + 1}. {p}" for i, p in enumerate(problems))
    raise RuntimeError(f"the script does not meet the brief ({where}), so nothing was "
                       f"rendered:\n{lines}")


def normalize_roles(beats):
    """Our own merge and trim must not move the four roles out of place."""
    if not beats:
        return beats
    for b in beats:
        if (b.get("role") or "").strip().lower() not in ROLES:
            b["role"] = "analysis"
    beats[0]["role"] = "hook"
    beats[-1]["role"] = "opinion"
    for b in beats[:-1]:
        if b["role"] == "opinion":
            b["role"] = "analysis"
            log("role fixed: an opinion tag before the last beat is read as analysis")
    if len(beats) > 2 and not any(b["role"] == "clip" for b in beats):
        beats[1]["role"] = "clip"
    return beats


def select_beats(beats, max_len, est_wps):
    """When the footage cannot carry every beat, choose whole beats on purpose.

    Keep the hook, the conclusion, and the analysis beat with the most substance, then as
    many of the rest as fit. Dropping the tail instead leaves half an argument, which is a
    different claim about the video rather than a shorter one.
    """
    def secs(bs):
        return sum(len(b["say"].split()) for b in bs) / est_wps
    if len(beats) <= 3 or secs(beats) <= max_len:
        return beats
    hook, opinion, middle = beats[0], beats[-1], beats[1:-1]

    def substance(b):
        return sum(ch.isdigit() for ch in b["say"]) * 3 + len(b["say"].split())

    keep = [max(middle, key=substance)] if middle else []
    for b in middle:
        if b in keep:
            continue
        trial = [hook] + sorted(keep + [b], key=beats.index) + [opinion]
        if secs(trial) <= max_len:
            keep.append(b)
    out = [hook] + sorted(keep, key=beats.index) + [opinion]
    dropped = len(beats) - len(out)
    if dropped:
        log(f"footage carries {max_len:.0f}s: kept the hook, the conclusion and "
            f"{len(keep)} analysis beat(s); dropped {dropped} whole beat(s)")
    return out


def trim_to_footage(beats, max_len, est_wps):
    """Shorten the script to what the footage can carry, never dropping the hook,
    the source clip or the closing opinion - only analysis beats, from the end."""
    def words(bs):
        return sum(len(b["say"].split()) for b in bs)
    while len(beats) > 3 and words(beats) / est_wps > max_len:
        drop = None
        for j in range(len(beats) - 2, 0, -1):
            if (beats[j].get("role") or "analysis") == "analysis":
                drop = j
                break
        if drop is None:
            break
        beats.pop(drop)
    return beats


def fact_check(beats, transcript, target_sec, n_beats):
    """A second pass over the script: drop what the transcript does not support,
    trim to length. The first beat (the hook) is never rewritten - only checked."""
    body = "\n".join(f"{i+1}. {b['say']}" for i, b in enumerate(beats))
    prompt = f"""You are checking a short video script against its source transcript.

TRANSCRIPT:
{transcript[:9000]}

SCRIPT BEATS:
{body}

Rules:
- Remove any claim the transcript does not support. Delete the beat or replace it with
  a claim that IS supported. Do not invent facts, numbers or names.
- Keep the total spoken words between {int(target_sec * 1.6)} and {int(target_sec * 2.2)}.
- Keep between {max(4, n_beats - 1)} and {n_beats} beats.
- The FIRST beat is the hook and must stay exactly as written, word for word.
- Each beat keeps its "visual" prompt; adjust it only if the beat's text changed.
- Same language and register as the script (Iraqi Arabic, simplified فصحى).

Reply with JSON only: {{"beats": [{{"say": "...", "visual": "..."}}]}}"""
    try:
        data = extract_json(llm_text(prompt))
    except Exception as e:
        log(f"fact-check skipped ({str(e)[:80]})")
        return beats
    new = [b for b in data.get("beats", []) if b.get("say") and b.get("visual")]
    if len(new) < 4:
        log("fact-check returned too few beats, keeping the original")
        return beats
    new[0] = beats[0]                       # the hook is never rewritten
    for i, b in enumerate(new):             # roles belong to the structure, not the wording
        if i < len(beats) and beats[i].get("role"):
            b["role"] = beats[i]["role"]
    new = normalize_roles(new)
    if not hook_ok(new[0]["say"]):
        log("hook guard: fact-check broke the opening, reverting")
        return beats
    if new != beats:
        log(f"fact-check: {len(beats)} beats -> {len(new)}")
    return new


def write_script(transcript, title, target_sec, n_beats, require_figure=False):
    best = None
    min_words = max(45, int(target_sec * 1.5))
    max_words = max(min_words + 20, int(target_sec * 2.1))
    prompt = SCRIPT_PROMPT.format(title=title or "unknown", transcript=transcript[:9000],
                                  target=target_sec, beats=n_beats)
    prompt += f"\n\nTarget spoken length: {min_words} to {max_words} words total."
    if require_figure:
        prompt += ("\n\nTHIS RUN: the hook MUST carry the single most shocking figure from the "
                   "source, written as a digit (9 million, 10%, 30%). A hook that only asks a "
                   "question without a figure in it is rejected.")
    for attempt in range(2):
        raw = llm_text(prompt)
        try:
            data = extract_json(raw)
            beats = [b for b in data.get("beats", [])
                     if b.get("say") and b.get("visual")]
            words = sum(len(b["say"].split()) for b in beats)
            hook_words = len(beats[0]["say"].split())
            if (len(beats) >= 4 and words >= 55 and hook_ok(beats[0]["say"])
                    and hook_words <= HOOK_MAX_WORDS):
                return data.get("title") or (title or "short"), beats
            clause_words = hook_clause_words(beats[0]["say"]) if beats else 0
            if beats and clause_words > HOOK_CLAUSE_WORDS and hook_words <= HOOK_MAX_WORDS:
                log(f"hook first clause too long ({clause_words} words): "
                    f"{beats[0]['say'][:60]!r}")
                prompt = prompt + (f"\n\nYour hook's first clause was {clause_words} words, "
                                   f"which takes more than three seconds to say. Rewrite the "
                                   f"whole script so the hook is two parts: a first clause of "
                                   f"{HOOK_CLAUSE_WORDS} words or fewer, a break (..), then the "
                                   f"rest of the hook.")
            if beats and hook_words > HOOK_MAX_WORDS:
                log(f"hook too long ({hook_words} words): {beats[0]['say'][:60]!r}")
                prompt = prompt + (f"\n\nYour hook was {hook_words} words, which takes more than "
                                   f"six seconds to say. Rewrite the whole script with a hook of "
                                   f"{HOOK_MAX_WORDS} words or fewer that still opens with a "
                                   f"problem, a number or a question.")
            if beats and not hook_ok(beats[0]["say"]):
                log(f"hook rejected: {beats[0]['say'][:60]!r}")
                prompt = prompt + ("\n\nYour hook broke the rule: it opens with a greeting or a "
                                   "preamble. Rewrite the whole script with a hook that opens with a "
                                   "problem, a shocking number or a curiosity question.")
            if beats and len(beats) >= 4:
                # everything but the hook is usable: repair the hook instead of the script
                fixed = fix_hook(beats, title, transcript=transcript)
                if (fixed[0]["say"] != beats[0]["say"]
                        and len(fixed[0]["say"].split()) <= HOOK_MAX_WORDS
                        and hook_clause_words(fixed[0]["say"]) <= HOOK_CLAUSE_WORDS):
                    return data.get("title") or (title or "short"), fixed
                best = (data.get("title") or (title or "short"), beats)
            log(f"script too thin ({len(beats)} beats, {words} words), retrying")
        except Exception as e:
            log(f"script parse failed ({e}), retrying")
        prompt = prompt + "\n\nYour previous reply was unusable. JSON only, no markdown."
    if best and len(best[1]) >= 4:
        fixed = fix_hook(best[1], title, transcript=transcript)
        if (fixed[0]["say"] != best[1][0]["say"]
                and len(fixed[0]["say"].split()) <= HOOK_MAX_WORDS):
            # the repaired beats, not `best`: best still holds the rejected hook
            return best[0], fixed
    raise RuntimeError("could not get a usable script")


# -------------------------------------------------------------------- voice
def tts_edge(text, out_mp3, voice):
    import asyncio
    import edge_tts

    async def go():
        # boundary="WordBoundary" is what makes the service send per-word timings.
        # edge-tts defaults to SentenceBoundary, so without it the stream carries no
        # WordBoundary metadata at all, bounds comes back empty, and the captions fall
        # back to proportional timing - the drift this function exists to avoid.
        comm = edge_tts.Communicate(text, voice, rate="+6%", boundary="WordBoundary")
        audio, bounds = b"", []
        async for ch in comm.stream():
            if ch["type"] == "audio":
                audio += ch["data"]
            elif ch["type"] == "WordBoundary":
                bounds.append({"t": ch["offset"] / 1e7, "d": ch["duration"] / 1e7,
                               "w": ch["text"]})
        Path(out_mp3).write_bytes(audio)
        return bounds

    return asyncio.run(asyncio.wait_for(go(), timeout=25))


def tts_gtts(text, out_mp3):
    from gtts import gTTS
    gTTS(text=text, lang="ar", slow=False).save(out_mp3)
    return []


def synthesize(beats, workdir, voice):
    """One audio file per beat. Returns [(path, duration, word_bounds)]."""
    global VOICE_KIND
    VOICE_KIND = "synthesized (edge-tts)" if voice != "gtts" else "synthesized (gtts)"
    out = []
    edge_ok = voice != "gtts"
    for i, b in enumerate(beats):
        path = workdir / f"voice_{i:02d}.mp3"
        bounds = []
        if edge_ok:
            try:
                bounds = tts_edge(b["say"], path, voice)
            except Exception as e:
                # no silent engine swap: gTTS is a different voice, and a video that
                # quietly changes voice is worse than a run that stops and says why
                raise SystemExit(
                    f"yt2short: edge-tts failed on beat {i} ({str(e)[:80]}). Nothing was rendered. "
                    f"This build does not fall back to gTTS on its own, because that is a "
                    f"different voice, not a retry. Either pass --voice gtts to ask for the "
                    f"fallback engine deliberately, or pass --voice-dir with one cloned "
                    f"line_NN.wav per beat.") from e
        else:
            bounds = tts_gtts(b["say"], path)
        if not path.exists() or path.stat().st_size < 1000:
            raise SystemExit(
                f"yt2short: the voice file for beat {i} came out empty or missing ({path}). "
                f"Nothing was rendered.")
        out.append((path, ffprobe_duration(path), bounds))
    return out


def synthesize_habibi(beats, workdir, edge_voice):
    """The cloned voice. Falls back to edge-tts - loudly - if it cannot run.

    The fallback is deliberate and visible: a finished short in the generic neural
    voice is useful, a dead job is not. The log says which voice actually shipped.
    """
    global VOICE_KIND
    try:
        import voice_habibi as vh
    except Exception as e:
        log(f"voice: the habibi backend is missing ({type(e).__name__}: {e})")
        log(f"voice: FALLING BACK to edge-tts {edge_voice} - generic voice, NOT the clone")
        out = synthesize(beats, workdir, edge_voice)
        VOICE_KIND = "synthesized (edge-tts, cloned backend fell back)"
        return out

    ok, why = vh.available()
    if not ok:
        log(f"voice: habibi backend cannot run here ({why})")
        log(f"voice: FALLING BACK to edge-tts {edge_voice} - generic voice, NOT the clone")
        out = synthesize(beats, workdir, edge_voice)
        VOICE_KIND = "synthesized (edge-tts, cloned backend fell back)"
        return out
    cfg = vh.config()
    if cfg["problems"]:
        log("voice: habibi backend is not configured: " + "; ".join(cfg["problems"]))
        log(f"voice: FALLING BACK to edge-tts {edge_voice} - generic voice, NOT the clone")
        out = synthesize(beats, workdir, edge_voice)
        VOICE_KIND = "synthesized (edge-tts, cloned backend fell back)"
        return out

    log(f"synthesising the voice (habibi-irq cloned, reference {Path(cfg['ref']).name}, "
        f"nfe={cfg['nfe']})")
    try:
        paths = vh.synthesize_beats([b["say"] for b in beats], workdir, log=log, cfg=cfg)
    except Exception as e:
        log(f"voice: habibi synthesis failed: {type(e).__name__}: {str(e)[:300]}")
        log(f"voice: FALLING BACK to edge-tts {edge_voice} - the short will NOT have "
            f"the cloned voice")
        return synthesize(beats, workdir, edge_voice)
    vh.release()          # the model is ~1.5 GB and the caption step needs the RAM
    VOICE_KIND = "cloned (habibi-irq)"
    return [(p, ffprobe_duration(p), []) for p in paths]


# ------------------------------------------------------------------ scenes
SCENE_STYLE = (", cinematic, dramatic lighting, shallow depth of field, vertical 9:16 "
               "composition, photorealistic, highly detailed, no text, no watermark, no logo")


def fetch_image(prompt, out_path, seed):
    q = urllib.parse.quote(prompt + SCENE_STYLE, safe="")
    url = (f"https://image.pollinations.ai/prompt/{q}"
           f"?width=1080&height=1920&nologo=true&seed={seed}")
    for attempt in range(4):
        try:
            data = http_get(url, timeout=180)
            if data[:2] == b"\xff\xd8" or data[:8].startswith(b"\x89PNG"):
                Path(out_path).write_bytes(data)
                return True
        except Exception as e:
            log(f"image attempt {attempt + 1} failed: {str(e)[:100]}")
        time.sleep(4 + attempt * 4)
    return False


def make_scenes(beats, workdir, images_dir=None):
    paths = []
    for i, b in enumerate(beats):
        seed = int(hashlib.md5(b["visual"].encode()).hexdigest()[:6], 16) % 100000
        p = workdir / f"scene_{i:02d}.jpg"
        if images_dir:
            for ext in (".jpg", ".jpeg", ".png"):
                cand = Path(images_dir) / f"scene_{i:02d}{ext}"
                if cand.exists():
                    p = cand
                    break
        if p.exists() and p.stat().st_size > 5000:
            paths.append(p)
            continue
        ok = fetch_image(b["visual"], p, seed)
        if not ok:
            raise RuntimeError(f"could not generate the scene image for beat {i}")
        paths.append(p)
    return paths


# ---------------------------------------------------------------- captions
def ass_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def caption_lines(text, max_words=4):
    words = text.split()
    lines, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or w.endswith((".", "؟", "!", "،", ":", "؛")):
            lines.append(" ".join(cur))
            cur = []
    if cur:
        lines.append(" ".join(cur))
    merged = []
    for ln in lines:
        if merged and len(ln.split()) < 2:
            merged[-1] = merged[-1] + " " + ln
        else:
            merged.append(ln)
    return merged


ALIGN_MIN = 0.75        # share of script words the aligner must match before we trust it
_ASR = None


def asr_model():
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel
        _ASR = WhisperModel("small", device="cpu", compute_type="int8")
    return _ASR


def _norm_word(w):
    return re.sub(r"[^\w\u0600-\u06FF]", "", (w or "").lower())


def align_words(audio_path, say):
    """Word timings for the script's own words, forced from the rendered audio.

    The karaoke must not depend on the voice vendor emitting word boundaries: ar-IQ
    voices do not, and the dialect is what the client asked for, so the highlight is
    taken from the audio itself. Returns ([(start, dur, word)], quality) where quality
    is the share of script words the aligner could actually place.
    """
    script = [w for w in (say or "").split() if _norm_word(w)]
    if not script:
        return [], 0.0
    try:
        segs, _info = asr_model().transcribe(str(audio_path), language="ar",
                                             vad_filter=False, word_timestamps=True)
        heard = [w for sg in segs for w in (sg.words or [])]
    except Exception as e:
        log(f"alignment failed ({str(e)[:60]})")
        return [], 0.0
    if not heard:
        return [], 0.0
    # character-level matching, not word-level: an ASR that writes a dialect word
    # differently still agrees on most of its letters, so the timings survive
    def flatten(words):
        buf, spans = [], []
        for w in words:
            n = _norm_word(w)
            if not n:
                spans.append(None)
                continue
            spans.append((len("".join(buf)), len("".join(buf)) + len(n)))
            buf.append(n)
        return "".join(buf), spans

    b_str, b_spans = flatten(script)
    a_str, a_spans = flatten([w.word for w in heard])
    sm = difflib.SequenceMatcher(None, b_str, a_str, autojunk=False)
    b2a = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            b2a[blk.a + k] = blk.b + k
    times = {}
    for i, span in enumerate(b_spans):
        if not span:
            continue
        hit = None
        for c in range(span[0], span[1]):
            if c in b2a:
                hit = b2a[c]
                break
        if hit is None:
            continue
        for j, aspan in enumerate(a_spans):
            if aspan and aspan[0] <= hit < aspan[1]:
                times[i] = [float(heard[j].start),
                            max(0.06, float(heard[j].end) - float(heard[j].start))]
                break
    quality = len(times) / len(script)
    if not times:
        return [], 0.0
    # every word needs a time: interpolate the unmatched ones between their neighbours
    known = sorted(times)
    for i in range(len(script)):
        if i in times:
            continue
        prev = max([k for k in known if k < i], default=None)
        nxt = min([k for k in known if k > i], default=None)
        if prev is not None and nxt is not None:
            span = times[nxt][0] - (times[prev][0] + times[prev][1])
            step = span / max(1, nxt - prev)
            times[i] = [times[prev][0] + times[prev][1] + step * (i - prev - 1), max(0.06, step)]
        elif prev is not None:
            times[i] = [times[prev][0] + times[prev][1], 0.20]
        else:
            times[i] = [max(0.0, times[nxt][0] - 0.20 * (nxt - i)), 0.20]
    stamps = [(times[i][0], times[i][1], script[i]) for i in range(len(script))]
    return stamps, quality


def beat_stamps(beat, path, dur, bounds):
    """Word timings for one beat, and where they came from."""
    if bounds:                                   # the voice vendor gave real timings
        return [(b["t"], max(0.06, b["d"]), b["w"]) for b in bounds], "tts", 1.0
    stamps, q = align_words(path, beat["say"])
    if stamps and q >= ALIGN_MIN:
        return stamps, "asr", q
    return [], "none", q


def build_captions(beats, voices, start_offset):
    """Line-level Arabic captions, timed inside each beat by share of characters."""
    if CAPTIONS_VERBATIM:
        # one caption per beat: the script's own text, on screen for exactly as long as
        # that beat's audio, never held past it and never re-worded from the audio
        out = []
        t = start_offset
        for beat, (_path, dur, _bounds) in zip(beats, voices):
            out.append((t, t + max(0.3, dur - 0.02), beat["say"]))
            t += dur + GAP
        return out
    events = []
    t = start_offset
    aligned = []
    for beat, (path, dur, bounds) in zip(beats, voices):
        stamps, src, q = beat_stamps(beat, path, dur, bounds)
        if src == "asr":
            log(f"karaoke alignment on the audio: {q * 100:.0f}% of the words placed")
        elif src == "none":
            log(f"karaoke off for one beat: the aligner placed only {q * 100:.0f}% of the words")
        aligned.append(stamps)
    events = []
    t = start_offset
    for beat, (path, dur, _bounds), stamps in zip(beats, voices, aligned):
        if stamps:                                   # real word timings, vendor or aligned
            words = [b[2] for b in stamps]
            starts = [b[0] for b in stamps]
            ends = [b[0] + b[1] for b in stamps]
            groups, cur = [], []
            for i, w in enumerate(words):
                cur.append(i)
                if len(cur) >= 8 or w.endswith((".", "؟", "!", "،")):
                    groups.append(cur)
                    cur = []
            if cur:
                groups.append(cur)
            # a one- or two-word line renders as a tiny box of its own, alone in the lower
            # third: fold such a tail into the line before it
            if len(groups) > 1 and len(groups[-1]) < 3:
                groups[-2].extend(groups.pop())
            for g in groups:
                text = " ".join(words[i] for i in g)
                s, e = starts[g[0]], ends[g[-1]] + 0.10
                wl = [(starts[i] - s, max(0.06, ends[i] - starts[i]), words[i]) for i in g]
                events.append((t + s, t + min(e, dur), text, wl))
        else:                                        # gTTS: distribute by characters
            lines = caption_lines(beat["say"])
            total_chars = sum(len(l) for l in lines) or 1
            cur = t
            for line in lines:
                share = len(line) / total_chars
                d = max(0.9, dur * share)
                events.append((cur, min(cur + d, t + dur), line))
                cur += d
        t += dur + GAP
    # a blank band between chunks reads as a bug: hold each line until the next begins
    held = []
    for i, ev in enumerate(events):
        s0, e0 = ev[0], ev[1]
        if i + 1 < len(events):
            nxt = events[i + 1][0]
            # hold the line until the next one starts, but never past it: each group's end
            # carried a flat 0.10s tail, which could exceed the next group's start and
            # drew two caption boxes on the same frames (seen in a real 27s render)
            e0 = max(s0 + 0.15, nxt - 0.02)
        else:
            # the trailing hold keeps the last line up for a moment after the voice, but
            # it must never outlive the render: a flat +8.0s put the last caption 7.2s
            # past the end of a 27s short, so the end is clamped to the video's length
            e0 = min(e0 + 8.0, t)
        held.append((s0, e0) + tuple(ev[2:]))
    return held


CAP_FONT_PATH = os.environ.get(
    "YT2SHORT_FONT", str(Path(__file__).resolve().parent / "NotoSansArabic.ttf"))
REJECTS = []
REJECT_WHY = []      # why each cut was rejected: the gate's message has to say which
YAW_MAX = 0.60          # nose offset / eye distance; measured: frontal 0.2-0.35,
                        # 3/4 turn 0.6-0.85, profile 1.4-2.6, so 0.5 splits them.
                        # Scanning a candidate stretch may use this looser value.
YAW_HELD = 0.45         # a frame that is HELD on screen for seconds has to be clearly
                        # frontal: both eyes and the mouth toward camera. A frame at 0.58
                        # passes the scan and still reads as turned to a viewer, so the
                        # verification of the frames we actually ship uses this.
FACE_MIN_H = 0.12
CAP_FONT_SIZE = 78
# The karaoke word highlight is off by default. The caption style draws an opaque box
# (BorderStyle 3), and libass draws one box per karaoke segment, so a karaoke line came
# out as a row of separate boxes around single words, with the not-yet-spoken words in
# the secondary colour (dark grey on the box). One box per line reads; the highlight
# can still be asked for with YT2SHORT_KARAOKE=1.
KARAOKE = os.environ.get("YT2SHORT_KARAOKE") == "1"
# One caption per beat, the script's own words, held for that beat's audio. The default
# splits a beat into karaoke groups and re-aligns them against the audio, which rewrites
# the text; a client who supplies the lines word for word needs them on screen as written.
CAPTIONS_VERBATIM = False
# where the caption block sits. bottom is the default; top keeps the lower third clear of
# the platform's own UI (TikTok, Reels and Shorts all draw there)
CAP_POS = (os.environ.get("YT2SHORT_CAPTION_POS") or "bottom").strip().lower()
CAP_MAX_WIDTH = int(W * 0.86)          # safe margin on both sides
CAP_WARN = []


def measure_text(text, size=CAP_FONT_SIZE):
    from PIL import ImageFont
    try:
        f = ImageFont.truetype(CAP_FONT_PATH, size)
        return float(f.getlength(text))
    except Exception:
        return float(len(text) * size * 0.55)


def wrap_caption(text, max_px=CAP_MAX_WIDTH, size=CAP_FONT_SIZE):
    """Break a caption into lines that fit inside the safe width."""
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and measure_text(trial, size) > max_px:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines or [text]


CAP_MARGIN_V = 400      # distance from the bottom edge; raised when the source has text


CAP_MASK = False        # card sources carry their own captions: ours masks them
CAP_BAND = None         # (y0, y1) as fractions of the frame height
CARD_CROPPED = False    # the source's own captions are no longer in the frame
CARD_BOTTOM = 0.0       # where the card ends in the rendered frame, as a fraction


def card_text_band(frames):
    """Where the source's own captions sit, measured on its frames: dark text rows across
    the middle of the frame, below the photo card and above the avatar."""
    import numpy as np
    from PIL import Image
    rows_hit = []
    for f in frames[:12]:
        try:
            im = Image.open(f).convert("L")
        except Exception:
            continue
        if im.width > 480:
            im = im.resize((480, int(im.height * 480 / im.width)))
        g = np.asarray(im).astype(float)
        h, w = g.shape
        mid = g[:, int(w * 0.30):int(w * 0.70)]
        dark = (mid < 110).mean(axis=1)
        for y in range(int(h * 0.50), int(h * 0.72)):
            if 0.02 < dark[y] < 0.55:
                rows_hit.append(y / h)
    if not rows_hit:
        return None
    y0, y1 = float(min(rows_hit)), float(max(rows_hit))
    if y1 - y0 < 0.02:
        return None
    log(f"source's own captions sit at {y0 * 100:.0f}%-{y1 * 100:.0f}% of the frame; ours "
        f"are boxed over that band")
    return (y0, y1)


def caption_margin_for_band(band):
    """Put the captions above the source's own text band, or say it cannot be done."""
    if not band:
        return 400
    y0, y1 = band
    if CAP_MASK:
        global CAP_BAND
        # our strip goes just ABOVE the source's own text, not on top of it: the source's
        # captions roll, so a box over them cannot be trusted to cover them
        if CARD_CROPPED:
            # the source's text is not in the frame at all, so the band given IS the band
            CAP_BAND = (y0, y1)
        else:
            CAP_BAND = (max(0.0, y0 - 0.075), max(0.02, y0 - 0.012))
        mid = (CAP_BAND[0] + CAP_BAND[1]) / 2
        margin = int((1.0 - mid) * H) - 46
        log(f"captions boxed on the source's own band at {margin}px from the bottom")
        return max(120, margin)
    if y0 < 0.45:
        raise RuntimeError(
            f"the source's own on-screen text covers from {y0 * 100:.0f}% to {y1 * 100:.0f}% "
            f"of the frame height, which leaves no clean place to put the captions")
    margin = int((1.0 - y0) * H) + 70
    log(f"source text band {y0 * 100:.0f}%-{y1 * 100:.0f}% of the frame: captions moved to "
        f"{margin}px from the bottom, above it")
    return margin


def write_ass(events, path, title=None):
    # a card source carries its own captions in the same place ours go: ours is drawn on an
    # opaque box that covers them, black on white, so the frame never shows two texts
    if CAP_MASK:
        # his own captions: bold white on a black bar. BorderStyle 3 fills the box with
        # the outline colour, so the box is black and the text stays white.
        cap_style = (f"Style: Cap,{FONT},84,&H00FFFFFF,&H005A5A6E,&H00000000,&H00000000,"
                     f"-1,0,0,0,100,100,0,0,1,3,0,5,64,64,0,1")
        mask_style = (f"Style: Mask,{FONT},20,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,"
                      f"0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1")
    else:
        # a caption has to survive a bright frame and real footage: big type, a heavy dark
        # outline and a shadow, over one translucent scrim drawn behind the whole caption
        # area (see below) rather than a solid plate under every line
        cap_style = (f"Style: Cap,{FONT},120,&H00FFFFFF,&H00FFFFFF,&H00101010,&H90000000,"
                     f"-1,0,0,0,100,100,0,0,1,7,3,{2 if CAP_POS == 'bottom' else 8},"
                     f"130,130,{CAP_MARGIN_V if CAP_POS == 'bottom' else 300},1")
        scrim_style = (f"Style: Scrim,{FONT},20,&H00FFFFFF,&H00FFFFFF,&HFF000000,&HFF000000,"
                       f"0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1")
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
{cap_style}
Style: Title,{FONT},46,&H00FFFFFF,&H0000D7FF,&H00101010,&H90000000,-1,0,0,0,100,100,0,0,3,3,1,8,90,90,110,1
{mask_style if CAP_MASK else scrim_style}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    if not CAP_MASK and events:
        # one scrim behind the caption area for the whole render: the text keeps its
        # outline and shadow, and no line carries its own plate
        _total = max(ev[1] for ev in events)
        if CAP_POS == "top":
            _y0, _y1 = 0, int(H * 0.42)
        else:
            _y0, _y1 = int(H * 0.58), H
        scrim = (f"{{\\an7\\pos(0,0)\\p1\\c&H000000&\\bord0\\shad0\\alpha&H6E&}}"
                 f"m 0 {_y0} l {W} {_y0} l {W} {_y1} l 0 {_y1}{{\\p0}}")
        lines.append(f"Dialogue: 0,0:00:00.00,{ass_time(_total)},Scrim,,0,0,0,,{scrim}\n")
    # no burned title card: it duplicated the spoken hook at 46px, which is unreadable
    # on a phone, and it competed with the karaoke captions. The hook caption carries it.
    for ev in events:
        s, e, text = ev[0], ev[1], ev[2]
        words = ev[3] if len(ev) > 3 else None
        text = text.replace("{", "(").replace("}", ")")
        head = "{\\fad(90,70)\\fscx88\\fscy88\\t(0,110,\\fscx100\\fscy100)}"
        if CAP_MASK and CAP_BAND:
            # the box has to be sized from the lines that will actually be drawn, not from
            # the raw beat text: a beat that wraps to two lines needs a taller bar
            _wrapped = wrap_caption(text.replace("..", " ").strip())
            _nlines = max(1, len(_wrapped))
            _y1 = int(CAP_BAND[1] * H)
            _y0 = int(CAP_BAND[0] * H)
            box = (f"{{\\an7\\pos(0,0)\\p1\\c&H000000&\\bord0\\shad0}}"
                   f"m 0 {_y0} l {W} {_y0} l {W} {_y1} l 0 {_y1}{{\\p0}}")
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Mask,,0,0,0,,{box}\n")
            head += f"{{\\an8\\pos({W // 2},{int(CAP_BAND[0] * H) + 62})}}"
        fits = measure_text(text) <= CAP_MAX_WIDTH
        if CAP_MASK:
            # a black bar under every caption; karaoke is off here because a beat whose
            # word stamps are partial came out with no text at all on the card frames.
            # the ".." pause marker is for the voice, not for the screen: in RTL it renders
            # as a leading ellipsis, which reads as a broken sentence.
            lines_txt = _wrapped
            body = "\\N".join(lines_txt) if lines_txt else text
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{head}{body}\n")
            continue
        if words and fits and KARAOKE:
            # the spoken word lights up: \k fills each word in order
            parts, cursor = [], 0.0
            for ws, wd, wtext in words:
                gap = max(0.0, ws - cursor)
                if gap > 0.02:
                    parts.append(f"{{\\k{int(round(gap * 100))}}}")
                parts.append(f"{{\\k{max(2, int(round(wd * 100)))}}}{wtext.replace('{', '(').replace('}', ')')}")
                cursor = ws + wd
            body = " ".join(parts)
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{head}{body}\n")
        else:
            parts = []
            _lines = wrap_caption(text)
            if len(_lines) > 2:
                # a caption block is two lines at most on a phone: split the words in half
                # and let the per-line shrink below handle the width
                _w = text.split()
                _mid = (len(_w) + 1) // 2
                _lines = [" ".join(_w[:_mid]), " ".join(_w[_mid:])]
            for ln in _lines:
                wpx = measure_text(ln)
                if wpx > CAP_MAX_WIDTH:      # still too wide: shrink this line
                    scale = max(50, int(CAP_FONT_SIZE * CAP_MAX_WIDTH / wpx))
                    parts.append(f"{{\\fs{scale}}}{ln}")
                    CAP_WARN.append((ln, int(wpx)))
                else:
                    parts.append(ln)
            body = "\\N".join(parts)
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Cap,,0,0,0,,{head}{body}\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- assembly
def download_source(url, workdir):
    """Download the source video so its own footage can be cut into the short.

    yt-dlp is refused from a hosting IP, so when it fails the same public instance that
    already supplied the transcript fetches the media. Measured 22 Dec: yt-dlp rc=1 on the
    host while the instance handed over the 1080p file in seconds."""
    out = workdir / "source.mp4"
    if out.exists() and out.stat().st_size > 100000:
        return out
    if shutil.which("yt-dlp"):
        try:
            run(["yt-dlp", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
                 "--merge-output-format", "mp4", "--no-warnings", "-o", str(out)]
                + cookie_args() + [url], timeout=1800)
            if out.exists():
                return out
            log("yt-dlp produced no file, falling back to the instance")
        except Exception as e:
            log(f"yt-dlp download failed ({str(e)[:120]}), falling back to the instance")
    try:
        return proxy_download(url, workdir)
    except Exception as e:
        log(f"instance refused the media ({str(e)[:100]}), reading the watch page instead")
        return watch_page_media(url, workdir)


def watch_page_media(url, workdir, max_height=1080):
    """The source media straight out of the watch page's player response.

    The public instance refuses a hosting IP (403, three tries), but youtube.com serves the
    watch page itself and that page carries the same signed media URLs an API call would
    return. No API, no key, no third party."""
    html = http_get(url, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"),
        "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
    }).decode("utf-8", errors="ignore")
    m = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;\s*(?:var|</script>)", html, re.S)
    if not m:
        raise RuntimeError("the watch page returned no player response")
    pr = json.loads(m.group(1))
    sd = pr.get("streamingData") or {}
    fmts = list(sd.get("adaptiveFormats") or []) + list(sd.get("formats") or [])

    def _h(f):
        h = f.get("height")
        if h:
            return int(h)
        mm = re.search(r"x(\d+)", f.get("resolution") or "")
        return int(mm.group(1)) if mm else None

    vids = [f for f in fmts if (f.get("mimeType") or "").startswith("video/mp4") and f.get("url")]
    auds = [f for f in fmts if (f.get("mimeType") or "").startswith("audio/mp4") and f.get("url")]
    if not vids:
        raise RuntimeError("the watch page carried no mp4 video stream")
    vids = [f for f in vids if (_h(f) or 9999) <= max_height] or vids
    vids.sort(key=lambda f: (_h(f) or 0), reverse=True)
    auds.sort(key=lambda f: f.get("bitrate") or 0, reverse=True)
    out = workdir / "source.mp4"
    vtmp = workdir / "wp_v.part.mp4"
    _download_to(vids[0]["url"], vtmp)
    if auds:
        atmp = workdir / "wp_a.part.m4a"
        _download_to(auds[0]["url"], atmp)
        run(["ffmpeg", "-y", "-v", "error", "-i", str(vtmp), "-i", str(atmp),
             "-c", "copy", "-movflags", "+faststart", str(out)])
        vtmp.unlink(missing_ok=True)
        atmp.unlink(missing_ok=True)
    else:
        vtmp.rename(out)
    log(f"watch page: source {out.stat().st_size / 1e6:.1f} MB at {_h(vids[0])}p")
    return out


_FACE_CASCADE = None


def _face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            import cv2
            _FACE_CASCADE = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except Exception:
            _FACE_CASCADE = False
    return _FACE_CASCADE


_YUNET = None
_YUNET_TRIED = False
YUNET_PATHS = [os.environ.get("YT2SHORT_YUNET", ""),
               str(Path(__file__).parent / "yunet.onnx"), "/tmp/y2.onnx"]


def _yunet():
    global _YUNET, _YUNET_TRIED
    if _YUNET_TRIED:
        return _YUNET
    _YUNET_TRIED = True
    try:
        import cv2
        for p in YUNET_PATHS:
            if p and Path(p).exists():
                _YUNET = cv2.FaceDetectorYN.create(p, "", (320, 320), 0.7, 0.3, 5000)
                break
    except Exception:
        _YUNET = None
    return _YUNET


def detect_face(path):
    """(score, face_height_frac, centre_x_frac) of the most prominent face, or None."""
    try:
        import cv2
        import numpy as np
        img = cv2.imread(str(path))
        if img is None:
            return None
        h, w = img.shape[:2]
        det = _yunet()
        if det is not None:
            det.setInputSize((w, h))
            _n, faces = det.detect(img)
            if faces is not None and len(faces):
                f = max(faces, key=lambda r: r[2] * r[3])
                x, y, fw, fh = f[:4]
                re_x, le_x, nose_x = float(f[4]), float(f[6]), float(f[8])
                rm_x, lm_x = float(f[10]), float(f[12])
                eye_d = abs(le_x - re_x) or 1e-6
                mouth_d = abs(lm_x - rm_x) or 1e-6
                yaw = ((nose_x - (re_x + le_x) / 2) / eye_d +
                       (nose_x - (rm_x + lm_x) / 2) / mouth_d) / 2
                # a real face has skin inside its box; a false positive on a window or a
                # room does not, and the detector alone will happily call that a face
                box = img[int(y):int(y + fh), int(x):int(x + fw)]
                if box.size:
                    b = box.astype(float)
                    br, bg, bb = b[:, :, 2], b[:, :, 1], b[:, :, 0]   # BGR -> R,G,B
                    skin_in = ((br > 95) & (bg > 40) & (bb > 20) &
                               (br > bg) & (br > bb) & (abs(br - bg) > 15)).mean()
                else:
                    skin_in = 0.0
                if skin_in < 0.22:
                    return None
                return float(f[14]), float(fh) / h, float(x + fw / 2) / w, float(yaw)
    except Exception:
        return None
    return None


def score_frame(path):
    """How usable a candidate frame is.

    Returns (detail, skin fraction, face height fraction, face width fraction, face frac).

    The face size comes from a frontal-face detector, not from counting skin pixels: a
    speaker turned in profile still has plenty of skin and used to win on size, which is
    how a dark profile shot got picked as a "good" cut. A profile now scores no face.
    """
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("RGB")
        a = np.asarray(im).astype(float)
        h, w = a.shape[:2]
        grey = a.mean(axis=2)
        std = float(grey.std())
        r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        skin = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & (abs(r - g) > 15)
        frac = float(skin.mean())
        top = skin[: int(h * 0.45), :]
        face_frac = float(top.mean())

        fh = fw = 0.0
        face = detect_face(path)
        yaw = 0.0
        if face:
            _score, fh, cx, yaw = face
            fw = fh
            # position is not a penalty: the crop is centred on the face below
        if fh == 0.0:
            # fallback when no detector is available: skin geometry, upper band only
            rows = np.where(top.sum(axis=1) > max(2, w * 0.02))[0]
            cols = np.where(top.sum(axis=0) > max(2, top.shape[0] * 0.02))[0]
            if len(rows) and len(cols):
                fh = float(rows[-1] - rows[0] + 1) / top.shape[0] * 0.6
                fw = float(cols[-1] - cols[0] + 1) / w
        return std, frac, fh, fw, face_frac, abs(yaw)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 9.0


def thumb(path):
    from PIL import Image
    import numpy as np
    return np.asarray(Image.open(path).convert("L").resize((16, 16))).astype(float)


def frames_differ(a_path, b_path):
    """Mean absolute difference of two 16x16 grey thumbnails (0 = identical)."""
    import numpy as np
    try:
        return float(np.abs(thumb(a_path) - thumb(b_path)).mean())
    except Exception:
        return 99.0


FOOTAGE_MODE = "face"       # "face" for the presenter's own footage, "visual" for source clips
CARD_MODE = False           # a graphic card (photo + captions on a white field), not footage


def _static_overlay(frames):
    """Fraction of the lower third that is static while the picture moves: burned-in
    captions sit still over moving video. Measured on 19 Dec: a source with its own
    captions scored 0.0015 median (max 0.0145), clean sources 0.0002-0.0004 (max 0.0018).
    """
    try:
        from PIL import Image
        import numpy as np
        vals = []
        for f1, f2 in zip(frames, frames[1:]):
            a = np.asarray(Image.open(f1).convert("L")).astype(float)
            b = np.asarray(Image.open(f2).convert("L")).astype(float)
            h = a.shape[0]
            lo = int(h * 0.60)
            A, B = a[lo:], b[lo:]
            gx = np.abs(np.diff(A, axis=1))
            gy = np.abs(np.diff(A, axis=0))
            g = np.zeros_like(A)
            g[:-1, 1:] = gx[:-1, :]
            g[1:, :-1] = gy[:, :-1]
            vals.append(float(((np.abs(A - B) < 4) & (g > 30)).mean()))
        if not vals:
            return 0.0, 0.0
        return float(np.median(vals)), float(max(vals))
    except Exception:
        return 0.0, 0.0


CAP_BAND = None       # (y0, y1) as fractions of frame height: the source's own text


def static_band(frames):
    """Where the source's own burned-in text sits, as (y0, y1) fractions of the height.

    Per row: the share of pixels that stay unchanged between frames while still carrying
    a strong edge. Burned captions are static over moving picture, so their rows light up.
    Used to PLACE our captions above the band, not to refuse the source - the footage can
    be good and the collision is still ours to avoid.
    """
    try:
        from PIL import Image
        import numpy as np
        rows_acc = None
        pairs = 0
        for f1, f2 in zip(frames, frames[1:]):
            a = np.asarray(Image.open(f1).convert("L")).astype(float)
            b = np.asarray(Image.open(f2).convert("L")).astype(float)
            if a.shape != b.shape:
                continue
            gx = np.abs(np.diff(a, axis=1))
            gy = np.abs(np.diff(a, axis=0))
            g = np.zeros_like(a)
            g[:-1, 1:] = gx[:-1, :]
            g[1:, :-1] = gy[:, :-1]
            rows = ((np.abs(a - b) < 4) & (g > 30)).mean(axis=1)
            rows_acc = rows if rows_acc is None else rows_acc + rows
            pairs += 1
        if rows_acc is None or pairs == 0:
            # rows_acc is a numpy array: `not rows_acc` raises ValueError for anything
            # with more than one element, the bare except below swallowed it, and this
            # function then returned None on every call - the band was never detected.
            return None
        rows = rows_acc / pairs
        h = len(rows)
        lo = int(h * 0.45)
        thr = 0.06
        hot = rows[lo:] > thr
        best = (0, 0, 0)
        cur_start = None
        for i, v in enumerate(list(hot) + [False]):
            if v and cur_start is None:
                cur_start = i
            elif not v and cur_start is not None:
                if i - cur_start > best[0]:
                    best = (i - cur_start, cur_start + lo, i + lo)
                cur_start = None
        if best[0] < 3:
            return None
        return (best[1] / h, best[2] / h)
    except Exception:
        return None


def _subject_in_crop(path):
    """Share of the frame's edge energy that falls inside the centred 9:16 crop. A shot
    whose subject sits outside the crop is not a shot."""
    try:
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(path).convert("L")).astype(float)
        h, w = a.shape
        gx = np.abs(np.diff(a, axis=1))
        gy = np.abs(np.diff(a, axis=0))
        g = np.zeros_like(a)
        g[:-1, 1:] = gx[:-1, :]
        g[1:, :-1] = gy[:, :-1]
        total = float(g.sum()) or 1.0
        cw = int(min(w, h * 9 / 16))
        x0 = (w - cw) // 2
        return float(g[:, x0:x0 + cw].sum()) / total
    except Exception:
        return 1.0


SHARP_SCAN = 1.3       # measured on 640 px scan frames: sharp median 2.52, blurred copies 1.07
SHARP_RENDERED = 0.7   # measured on rendered segments: median 1.11, min 0.92 - an upscale from
                       # a 720p source to 1080x1920 loses about half the Laplacian energy, so
                       # the scan floor would refuse every real cut. Two floors, measured.


def _visual_usable(path, floor=None):
    """Source-clip usability: no face required. The footage is the material being
    analysed, so what matters is that a frame can be held on screen: not black, not a
    flat colour, not blurred, not a slide or a document, not a static logo card."""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("RGB")
        if im.width > 640:                 # measure at a fixed width: the sharpness floor
            h = int(im.height * 640 / im.width)   # was calibrated on 640 px frames and a
            im = im.resize((640, h))              # 1080 px render reads "blurred" otherwise
        a = np.asarray(im).astype(float)
    except Exception as e:
        return False, {"why": f"unreadable ({str(e)[:30]})"}
    g = a.mean(axis=2)
    mean, std = float(g.mean()), float(g.std())
    if mean < 22:
        return False, {"why": "near-black", "mean": round(mean, 1)}
    if std < 12:
        return False, {"why": "flat frame", "std": round(std, 1)}
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                 - g[1:-1, :-2] - g[1:-1, 2:])
    sharp = float(lap.mean())
    # calibrated on 40 real frames scaled to 640 px: sharp ones median 2.75 (p25 2.14),
    # the same frames blurred to 3 px max 1.07, so 1.3 separates them
    if sharp < (floor if floor is not None else SHARP_SCAN):
        return False, {"why": "blurred", "sharp": round(sharp, 2)}
    white = float((g > 200).mean())
    if white > 0.45:
        return False, {"why": "slide or document", "white": round(white, 2)}
    # crop share is logged, not enforced: measured on 19 Dec it does not separate good
    # from bad (talking head median 0.41, dash cam 0.41, buds 0.36), so refusing on it
    # would refuse the good sources as often as the bad ones. A real subject detector is
    # a different piece of work.
    share = _subject_in_crop(path)
    face = detect_face(path)
    if face:
        # a face that is too dark or too soft is a bad shot even when the frame passes:
        # measured on the face crop, not the whole frame
        try:
            from PIL import Image
            import numpy as np
            im = Image.open(path).convert("RGB")
            fw, fh = im.size
            side = max(16, int(face[1] * fh))
            cx = int(face[2] * fw)
            cy = int(fh * 0.45)
            box = im.crop((max(0, cx - side // 2), max(0, cy - side // 2),
                           min(fw, cx + side // 2), min(fh, cy + side // 2)))
            fa = np.asarray(box.convert("L")).astype(float)
            f_bright = float(fa.mean())
            fg = fa
            fl = np.abs(4 * fg[1:-1, 1:-1] - fg[:-2, 1:-1] - fg[2:, 1:-1]
                        - fg[1:-1, :-2] - fg[1:-1, 2:]) if fg.shape[0] > 3 else np.zeros((1, 1))
            f_sharp = float(fl.mean())
            # measured, logged, NOT enforced: the numbers do not track perceived quality
            # across content types. A TV studio pitch measured 72.6 brightness / 3.83 face
            # sharpness and looks fine, while a dim phone video measured 92.1 / 4.15 and
            # looks bad. A floor on these would refuse the good source and pass the bad one,
            # so they are reported by the preflight and left out of the gate.
            pass
        except Exception:
            pass
    return True, {"mean": round(mean, 1), "sharp": round(sharp, 1),
                  "white": round(white, 2), "crop_share": round(share, 2)}


def _card_usable(path, floor=None):
    """A card format is mostly white by design, so the "slide or document" refusal does
    not apply: what has to hold is that the card carries a real photograph (detail) and is
    not a blank field. Measured on Bilal's own short, 19 Dec: white 0.81, sharp 3.66."""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(path).convert("RGB")
        if im.width > 640:
            im = im.resize((640, int(im.height * 640 / im.width)))
        g = np.asarray(im.convert("L")).astype(float)
    except Exception as e:
        return False, {"why": f"unreadable ({str(e)[:30]})"}
    mean, std = float(g.mean()), float(g.std())
    if mean < 22:
        return False, {"why": "near-black", "mean": round(mean, 1)}
    if std < 12:
        return False, {"why": "flat frame", "std": round(std, 1)}
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                 - g[1:-1, :-2] - g[1:-1, 2:])
    sharp = float(lap.mean())
    if sharp < (floor if floor is not None else SHARP_SCAN):
        return False, {"why": "blurred card", "sharp": round(sharp, 2)}
    return True, {"white": round(float((g > 200).mean()), 2), "sharp": round(sharp, 2)}


def card_source(frames):
    """Is the source a graphic card rather than footage? A card is a white field with a
    photograph and captions inside it: mostly white, detailed, and carrying a face that is
    too small to be a talking head. Bilal's own short measures white 0.81, sharp 3.66,
    a face in 18 of 27 frames at 0.10-0.17 of the frame height."""
    import numpy as np
    if not frames:
        return False, {}
    from PIL import Image
    whites, sharps, faces = [], [], 0
    for f in frames:
        try:
            im = Image.open(f).convert("RGB")
            if im.width > 640:
                im = im.resize((640, int(im.height * 640 / im.width)))
            g = np.asarray(im.convert("L")).astype(float)
        except Exception:
            continue
        whites.append(float((g > 200).mean()))
        lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1]
                     - g[1:-1, :-2] - g[1:-1, 2:])
        sharps.append(float(lap.mean()))
        if detect_face(f):
            faces += 1
    if not whites:
        return False, {}
    white = float(np.median(whites))
    sharp = float(np.median(sharps))
    need_faces = max(1, len(frames) // 4)
    ok = white >= 0.60 and sharp >= 1.5 and faces >= need_faces
    return ok, {"white": round(white, 2), "sharp": round(sharp, 2),
                "faces": faces, "frames": len(frames)}


def frame_usable(path, floor=None):
    """One gate, two modes. Returns (ok, detail)."""
    if CARD_MODE:
        return _card_usable(path, floor)
    if FOOTAGE_MODE == "face":
        face = detect_face(path)
        if not face:
            return False, {"why": "no face"}
        _score, fh, _cx, yaw = face
        if fh < FACE_MIN_H:
            return False, {"why": "face too small", "face_h": round(fh, 3)}
        if abs(yaw) > YAW_HELD:
            return False, {"why": "head turned", "yaw": round(yaw, 2)}
        return True, {"face_h": round(fh, 3), "yaw": round(yaw, 2)}
    return _visual_usable(path, floor)


def scan_source(source, workdir, step=2.0, start_at=None, span=None):
    # 2 s step: the scan is one ffmpeg pass and cheap on this box; a coarser step
    # can miss a brief turn between samples, which the per-moment check then catches.
    """One pass over the source, one small frame every `step` seconds."""
    dur = ffprobe_duration(source)
    if start_at is None:
        start_at = min(30.0, dur * 0.1)      # short files have no long intro to skip
    span = span or max(1.0, dur - start_at - max(1.0, dur * 0.05))
    out = workdir / "scan"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start_at:.1f}", "-t", f"{span:.1f}",
         "-i", str(source), "-vf", f"fps=1/{step},scale=640:-2", str(out / "f_%04d.jpg")])
    files = sorted(out.glob("f_*.jpg"))
    log(f"scanned {len(files)} frames from the source")
    return files, start_at, step


def _bg_signature(path):
    from PIL import Image
    import numpy as np
    a = np.asarray(Image.open(path).convert("RGB")).astype(float)
    h, w = a.shape[:2]
    edge = np.concatenate([a[:, : int(w * 0.12)].reshape(-1, 3),
                           a[:, -int(w * 0.12):].reshape(-1, 3)])
    return edge.mean(axis=0)


def place_cuts(starts, verified_runs, need=6.5, gap=5.0):
    """Put the cut points inside the footage that passed the gate, one per stretch where
    possible, and never two cuts on top of each other.

    Clamping every cut into the single longest stretch put the same four seconds on
    screen four times; a stretch shorter than a segment could not hold the cut at all,
    so every cut died as "no passing moment" and nothing rendered. And because the beat
    offsets follow the narration, which is shorter than the source, the early cuts piled
    up at the head of the footage and the first shot was shown twice.

    Returns (starts, moved, fits) where moved is "from->to" strings for the log.
    """
    fits = [(float(a), float(b)) for a, b, _n in verified_runs
            if float(b) - float(a) >= need + 0.5]
    if not fits:
        fits = [(max(0.0, float(b) - need - 0.5), float(b))
                for a, b, _n in verified_runs]
    if not fits:
        return list(starts), [], 0
    used = set()
    moved = []
    out, bounds = [], []
    for t in starts:
        order = sorted(range(len(fits)), key=lambda j: abs(fits[j][0] - float(t)))
        pick = next((j for j in order if j not in used), order[0])
        used.add(pick)
        s0, s1 = fits[pick]
        lo, hi = s0 + 0.5, max(s0 + 0.5, s1 - need)
        c = round(min(max(float(t), lo), hi), 2)
        if c != round(float(t), 2):
            moved.append(f"{float(t):.1f}->{c:.1f}")
        out.append(c)
        bounds.append((lo, hi))
    # forward: push a cut forward when it sits on top of the previous one
    for k in range(1, len(out)):
        if out[k] - out[k - 1] < gap:
            out[k] = round(min(out[k - 1] + gap, bounds[k][1]), 2)
    # backward: a cut pushed past its stretch pulls the ones before it back, never out
    # of their own stretch
    for k in range(len(out) - 2, -1, -1):
        if out[k + 1] - out[k] < gap:
            out[k] = round(max(out[k + 1] - gap, bounds[k][0]), 2)
    return out, moved, len(fits)


def merge_beats(beats, n):
    """Fewer cuts than beats: join neighbouring ANALYSIS beats so the narration still
    says everything but the video needs fewer visual moments.

    The hook and the closing opinion are never merged with anything: merging the hook
    with the beat after it produced an eighteen-word, eleven-second hook that the gate
    then refused, which is the gate being right and the merge being wrong.
    """
    if n >= len(beats):
        return beats
    if n <= 2 or len(beats) <= 2:
        return [beats[0], beats[-1]] if len(beats) > 1 else beats
    middle = list(range(1, len(beats) - 1))
    slots = max(1, n - 2)
    size = max(1, round(len(middle) / slots))
    out = [beats[0]]
    i = 0
    while i < len(middle):
        chunk = middle[i:i + size]
        if len(out) + 2 >= n and i + size < len(middle):
            chunk = middle[i:]
        say = " ".join(beats[j]["say"] for j in chunk)
        out.append({"say": say, "visual": beats[chunk[0]]["visual"], "role": "analysis"})
        i += len(chunk)
    out.append(beats[-1])
    log(f"cuts available: {n}; merged {len(beats)} beats into {len(out)} "
        f"(hook and opinion kept whole)")
    return out


def best_held_frame(seg, workdir, n=5):
    """Pick the frame the analysis is talking about, not whatever the clip ended on.

    Score candidates inside the context clip: a face (the founder) wins, then the frame
    with the most detail in the crop (a number, a product, a chart). Logged with the reason
    so a human can disagree with the choice.
    """
    try:
        d = workdir / "held_cands"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-v", "error", "-i", str(seg),
             "-vf", f"fps={max(1, n)}/3,scale=640:-2", str(d / "c_%02d.jpg")])
        cands = sorted(d.glob("c_*.jpg"))[:n]
        if not cands:
            return None, "no candidates"
        best, best_score, why = None, -1.0, ""
        for c in cands:
            face = detect_face(c)
            score = 0.0
            reason = ""
            if face:
                score = 1.0 + face[1]          # a face wins, and a bigger one wins more
                reason = f"face (h={face[1]:.2f})"
            else:
                score = _detail_coverage(c)
                reason = f"detail ({score:.3f})"
            if score > best_score:
                best, best_score, why = c, score, reason
        out = workdir / "held_frame.jpg"
        shutil.copyfile(best, out)
        log(f"held frame chosen: {best.name} - {why}")
        return out, why
    except Exception as e:
        log(f"held frame selection failed ({str(e)[:60]})")
        return None, "failed"


# Bilal's format: the context clip plays, then the picture STOPS and the analysis runs
# over the held frame. Off by default: when the frame gate rejects a beat the freeze is
# what turns a short into a slideshow, and a still picture is not what a clipping account
# posts. YT2SHORT_FREEZE_AFTER_CLIP=1 restores the old behaviour.
FREEZE_AFTER_CLIP = os.environ.get("YT2SHORT_FREEZE_AFTER_CLIP") == "1"


def still_segment(png, dur, out, framing="cover"):
    """A held frame for the length of a beat: the picture stops, the voice carries on.

    The still goes through the same framing choice as a moving clip. It used to hard-code
    a centre crop, so a held beat was framed differently from every other beat and
    --framing silently did nothing on the frozen path.
    """
    if framing == "blurfill":
        fc = ["-filter_complex",
              ("split=2[a][b];"
               "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
               "gblur=sigma=28,eq=brightness=-0.10:saturation=0.85[bg];"
               "[b]scale=1080:-2:flags=lanczos,unsharp=5:5:0.6[fg];"
               "[bg][fg]overlay=(W-w)/2:(H-h)/2,format=yuv420p")]
    else:
        fc = ["-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"]
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", f"{dur:.2f}",
         "-i", str(png)] + fc +
        ["-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-an", str(out)])
    return out.exists() and out.stat().st_size > 10000


def split_segment(source, runs, segdur, out, workdir):
    """Build one beat's visual from two cuts when no single stretch can hold it.

    Real shorts cut every few seconds; a source with four-second clean windows between
    spec cards is normal, and refusing it is a gate deciding the product cannot handle
    ordinary footage. Two halves from two stretches, each checked with the same gate.
    """
    half = round(segdur / 2.0, 2)
    cands = [(a, b) for a, b, _n in runs if (b - a) >= half + 0.5]
    if len(cands) < 2:
        return False
    parts = []
    for k, (a, _b) in enumerate(cands[:2]):
        t = round(a + 0.25, 2)
        p = workdir / f"{out.stem}_h{k}.mp4"
        try:
            render_video_segment(source, t, half, p, probe_dir=workdir)
            d = workdir / f"{out.stem}_hchk{k}"
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
            run(["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vf", "fps=1,scale=640:-2",
                 str(d / "f_%03d.jpg")])
            for f in sorted(d.glob("f_*.jpg")):
                ok, why = frame_usable(f)
                if not ok:
                    log(f"split shot half {k} rejected: {why}")
                    return False
        except Exception as e:
            log(f"split shot half {k} failed ({str(e)[:50]})")
            return False
        parts.append(p)
    lst = workdir / f"{out.stem}_h.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", str(out)])
    log(f"cut {out.stem}: built from two {half:.1f}s cuts, no stretch was long enough")
    return out.exists() and out.stat().st_size > 10000


def _detail_coverage(path):
    """Share of the centre of the 9:16 crop covered by strong detail: a rough
    "is there a subject here" measure. Weak: measured medians 0.012 (talking head),
    0.016 (product close-ups), 0.003 (kitchen b-roll), 0.001 (dim room), so it is
    advisory only, never a gate on its own."""
    try:
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(path).convert("L")).astype(float)
        h, w = a.shape
        gx = np.abs(np.diff(a, axis=1))
        gy = np.abs(np.diff(a, axis=0))
        g = np.zeros_like(a)
        g[:-1, 1:] = gx[:-1, :]
        g[1:, :-1] = gy[:, :-1]
        cw = int(min(w, h * 9 / 16))
        x0 = (w - cw) // 2
        c = g[:, x0:x0 + cw]
        ch, cc = c.shape
        core = c[int(ch * 0.25):int(ch * 0.75), int(cc * 0.2):int(cc * 0.8)]
        return float((core > 40).mean())
    except Exception:
        return 0.0


def preflight(source, workdir, step=2.0):
    """Score a source BEFORE cutting it, in plain language, with reasons.

    The operator picks the source, so the tool's job is to say whether this source can
    carry a short and why not - not to refuse silently.
    """
    frames, s0, st = scan_source(source, workdir / "preflight", step=step)
    dur = ffprobe_duration(source)
    total = len(frames) or 1
    ok_flags, faces, brights, sharps, details = [], [], [], [], []
    for f in frames:
        ok, _why = _visual_usable(f)
        ok_flags.append(ok)
        details.append(_detail_coverage(f))
        face = detect_face(f)
        if face:
            faces.append(1)
            try:
                from PIL import Image
                import numpy as np
                im = Image.open(f).convert("L")
                fw, fh = im.size
                side = max(16, int(face[1] * fh))
                cx, cy = int(face[2] * fw), int(fh * 0.45)
                box = im.crop((max(0, cx - side // 2), max(0, cy - side // 2),
                               min(fw, cx + side // 2), min(fh, cy + side // 2)))
                a = np.asarray(box).astype(float)
                brights.append(float(a.mean()))
                if a.shape[0] > 3:
                    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
                                 - a[1:-1, :-2] - a[1:-1, 2:])
                    sharps.append(float(lap.mean()))
            except Exception:
                pass
    med_txt, worst_txt = _static_overlay(frames)
    # longest run of frames that pass the visual checks
    best = cur = 0
    for ok in ok_flags:
        cur = cur + 1 if ok else 0
        best = max(best, cur)
    clean_s = best * step
    face_rate = len(faces) / total
    face_b = float(sorted(brights)[len(brights) // 2]) if brights else 0.0
    face_s = float(sorted(sharps)[len(sharps) // 2]) if sharps else 0.0
    detail_med = float(sorted(details)[len(details) // 2]) if details else 0.0
    reasons, verdict = [], "pass"
    if clean_s < 10:
        verdict = "fail"
        reasons.append(f"longest clean run is {clean_s:.0f}s; a short needs at least 10s "
                       f"of continuous usable footage")
    if med_txt > 0.003 or worst_txt > 0.008:
        verdict = "fail"
        reasons.append(f"the source carries its own on-screen text where we would caption "
                       f"(static overlay {med_txt:.4f} median, {worst_txt:.4f} worst)")
    if faces and face_b < 75:
        verdict = "fail"
        reasons.append(f"the faces are too dark for a phone screen (median brightness "
                       f"{face_b:.0f} of 255)")
    if faces and face_s < 5.0:
        verdict = "fail"
        reasons.append(f"the faces are too soft (median face sharpness {face_s:.1f})")
    if not faces and detail_med < 0.002:
        verdict = "fail"
        reasons.append("no face detected anywhere and almost no detail in the crop, so "
                       "there is nothing to hold a beat on")
    if verdict == "pass":
        if faces:
            reasons.append(f"a face is in frame on {face_rate * 100:.0f}% of samples, "
                           f"brightness {face_b:.0f}, sharpness {face_s:.1f}")
        else:
            reasons.append(f"no face, but detail holds in the crop ({detail_med:.3f})")
        reasons.append(f"longest clean run {clean_s:.0f}s of {dur:.0f}s")
    out = {"source": str(source), "duration_s": round(dur, 1),
           "samples": total, "usable_share": round(sum(ok_flags) / total, 2),
           "longest_clean_run_s": round(clean_s, 1),
           "face_share": round(face_rate, 2),
           "face_brightness": round(face_b, 1), "face_sharpness": round(face_s, 2),
           "detail_median": round(detail_med, 4),
           "text_overlay_median": round(med_txt, 4), "text_overlay_worst": round(worst_txt, 4),
           "verdict": verdict, "reasons": reasons}
    log(f"preflight: {verdict.upper()} - " + "; ".join(reasons))
    return out


def verify_run(source, t0, t1, workdir):
    """Check a candidate stretch second by second with the same detector and threshold."""
    d = workdir / "run"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    try:
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}", "-t", f"{max(1.0, t1 - t0):.2f}",
             "-i", str(source), "-vf", "fps=1,scale=640:-2", str(d / "f_%03d.jpg")])
    except Exception:
        return False
    files = sorted(d.glob("f_*.jpg"))
    if not files:
        return False
    for f in files:
        ok, why = frame_usable(f)
        if not ok:
            log(f"verified stretch rejected at {f.name}: {why}")
            return False
    return True


def best_stretch(frames, start_at, step, min_len=7.0):
    """Longest run of usable frames. In face mode the background must also hold still:
    a presenter whose background jumps between samples is a jump cut. B-roll has no
    presenter to protect, and splitting a panning clip on its background turned 10 s
    shots into 4 s runs - too short to hold a cut, so the picker reused one clip."""
    good = []
    for f in frames:
        ok, _why = frame_usable(f)
        if not ok:
            good.append(None)
            continue
        face = detect_face(f) or (0.0, 0.0, 0.5, 0.0)
        good.append((face[0], _bg_signature(f)))
    runs, cur = [], []
    for i, g in enumerate(good):
        if g is None:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur and FOOTAGE_MODE == "face":
            prev_bg = cur[-1][1]
            import numpy as np
            if float(np.linalg.norm(g[1] - prev_bg)) > 26:   # background changed
                runs.append(cur)
                cur = []
        cur.append((i, g[1], g[0]))
    if cur:
        runs.append(cur)
    if not runs:
        return []
    runs.sort(key=len, reverse=True)
    out = []
    for r in runs[:4]:
        t0 = start_at + r[0][0] * step
        t1 = start_at + r[-1][0] * step
        if t1 - t0 >= 4:
            out.append((t0, t1, len(r)))
    return out


def pick_clip_starts(source, count, workdir):
    """Sample candidates across the middle of the source and keep the ones with a speaker.

    Rejects flat or dark frames (low detail) and frames with nobody in them (no skin),
    then keeps the strongest, spaced apart so the cuts are not all from one moment.
    Each candidate keeps the path of the frame that was actually written, so the
    "is this picture different" pass never compares against a file that was not saved.
    """
    dur = ffprobe_duration(source)
    if dur <= 0:
        return [0.0] * count
    lo, hi = dur * 0.10, dur * 0.90
    n = max(count * 4, 20)
    step = (hi - lo) / n
    cands = []
    for i in range(n):
        t = lo + step * i + step * 0.5
        f = workdir / f"cand_{i:02d}.jpg"
        try:
            # judge the whole moment, not one frame: sample either side of the candidate
            # so a shot that pulls back or cuts to a slide a second later is rejected here
            worst = None
            for k, off in enumerate((0.0, 3.0)):
                tf = workdir / f"cand_{i:02d}_{k}.jpg"
                run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0, t + off):.2f}",
                     "-i", str(source), "-frames:v", "1", "-vf", "scale=640:-2", str(tf)])
                if not tf.exists():
                    worst = None
                    break
                m = score_frame(tf)
                worst = m if worst is None else (min(worst[0], m[0]), min(worst[1], m[1]),
                                                 min(worst[2], m[2]), min(worst[3], m[3]),
                                                 min(worst[4], m[4]), max(worst[5], m[5]))
            if worst is None:
                continue
            sd, skin, fh, fw, face_frac, yaw = worst
            f.write_bytes((workdir / f"cand_{i:02d}_0.jpg").read_bytes())
        except Exception:
            continue
        cands.append((round(t, 2), sd, skin, f, fh, fw, face_frac, yaw))
    if not cands:
        return [lo + step * i for i in range(count)]
    def _bright(f):
        try:
            from PIL import Image
            import numpy as np
            return float(np.asarray(Image.open(f).convert("L")).mean())
        except Exception:
            return 0.0

    # A usable cut needs a person who actually fills the frame: a wide stage shot, a
    # dark audience shot, or a slide/logo card all fail the face-size floor.
    def _usable(c, min_face_h, min_face_frac, min_std, min_bright, max_yaw=0.35):
        # c = (time, std, skin, path, face_h, face_w, face_frac, yaw)
        return (c[1] > min_std and c[2] > min_face_frac * 0.6
                and c[4] >= min_face_h and c[6] >= min_face_frac
                and c[7] <= max_yaw and _bright(c[3]) > min_bright)

    # a face that fills a real part of the frame; a wide stage shot or a slide cannot pass
    good = [c for c in cands if _usable(c, 0.18, 0.030, 22, 50, 0.30)]
    if len(good) < count:
        good += [c for c in cands if c not in good and _usable(c, 0.14, 0.020, 18, 38, 0.42)]
    pool = good or cands
    ranked = sorted(pool, key=lambda c: (c[2] * 100 + c[1]), reverse=True)
    chosen = []
    min_gap = max(6.0, dur * 0.05)
    for c in ranked:
        if len(chosen) >= count:
            break
        if all(abs(c[0] - o[0]) >= min_gap for o in chosen):
            chosen.append(c)
    # second pass: allow tighter spacing only if the picture is clearly different
    for c in ranked:
        if len(chosen) >= count:
            break
        if c in chosen:
            continue
        if all(c[3].exists() and o[3].exists() and frames_differ(c[3], o[3]) > 6.0
               for o in chosen):
            chosen.append(c)
    # never fill the last slots with a frame that failed the face test: better to
    # reuse a good moment with a small offset than to ship a profile or a slide
    for c in ranked:
        if len(chosen) >= count:
            break
        if c not in chosen and c in pool and _usable(c, 0.14, 0.020, 18, 38):
            chosen.append(c)
    # always return exactly `count` points: pad with spread-out times that are
    # not already in the list (a short source can leave the pool smaller)
    guard = 0
    while len(chosen) < count and guard < 60:
        guard += 1
        t = round(lo + (hi - lo) * ((len(chosen) + 0.5) / max(1, count)), 2)
        if any(abs(t - c[0]) < 2.0 for c in chosen):
            t = round(min(hi, t + 2.5 * guard), 2)
        f = workdir / f"cand_pad_{len(chosen):02d}.jpg"
        try:
            run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(source),
                 "-frames:v", "1", "-vf", "scale=640:-2", str(f)])
        except Exception:
            pass
        if not any(abs(t - c[0]) < 1.0 for c in chosen):
            chosen.append((t, 0.0, 0.0, f))
    log("cut points: " + ", ".join(f"{c[0]:.0f}s" for c in sorted(chosen)))
    return [c[0] for c in sorted(chosen)]


def pick_clip_starts_even(source_duration, count):
    """Spread the cuts across the middle of the source, skipping the intro and outro."""
    if source_duration <= 0:
        return [0.0] * count
    lo, hi = source_duration * 0.08, source_duration * 0.92
    step = (hi - lo) / max(1, count)
    return [round(lo + step * i + step * 0.25, 2) for i in range(count)]


def render_video_segment(clip, start, duration, out_path, probe_dir=None):
    """Real footage, cropped 9:16 onto the speaker - no blur fill, no small face
    floating over a blurred background."""
    from PIL import Image
    work = Path(probe_dir) if probe_dir else Path(out_path).parent
    probe = work / f"probe_{int(start * 100)}.jpg"
    try:
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(clip),
             "-frames:v", "1", "-vf", "scale=640:-2", str(probe)])
        iw, ih = Image.open(probe).size
    except Exception:
        iw, ih = 1280, 720
    probe_w, probe_h = iw, ih
    cw = int(round(ih * 9 / 16))
    cw = min(cw, iw)
    x = max(0, (iw - cw) // 2)
    face = detect_face(probe) if probe.exists() else None
    if not face:
        # the probe frame can miss the face (motion, a blink, a cut); look a moment later
        for extra in (0.6, 1.2, 1.8):
            alt = work / f"probe_{int(start * 100)}_{int(extra * 10)}.jpg"
            try:
                run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start + extra:.2f}",
                     "-i", str(clip), "-frames:v", "1", "-vf", "scale=640:-2", str(alt)])
                face = detect_face(alt)
                if face:
                    break
            except Exception:
                continue
    if face and face[1] < 0.15:
        face = None          # a small detection is usually a false positive (a window, a hand)
    if face and not (0.25 <= face[2] <= 0.75):
        face = None      # subject jammed against the edge of his own frame: reject the moment
    if face and face[1] < 0.15:
        face = None          # a small detection is usually a false positive (a window, a hand)
    if face:
        # a centred crop window has to fit inside the source with the face still centred:
        # if the subject is jammed against the frame edge, the camera operator got it wrong
        _cw = min(1.0, (9 / 16) / max(1e-6, (probe_w / max(1e-6, probe_h))))
        _half = _cw / 2
        if _cw < 0.98 and not (_half <= face[2] <= 1 - _half):
            face = None
    if not face:
        if FOOTAGE_MODE == "visual" or CARD_MODE:
            # source clips need no face: centre the crop on the frame and carry on
            face = (0.0, 0.0, 0.5, 0.0)
        else:
            # no face to centre on: do not guess a crop, let the caller move the in-point
            raise RuntimeError("no face in the probe frame")
    _score, _fh, cx = face[0], face[1], face[2]
    x = int(round(cx * iw - cw / 2))              # crop centred on the face
    x = max(0, min(iw - cw, x))
    # crop from whatever the real frame is (the source may be vertical, 4:3 or 16:9):
    # the width is always 9:16 of the frame height, and the window is centred on the face
    cx = face[2]
    vf = (f"crop=w='min(iw\\,ih*9/16)':h='ih'"
          f":x='max(0\\,min(iw-ow\\,{cx:.4f}*iw-ow/2))':y=0,"
          f"scale={W}:{H}:flags=lanczos,unsharp=5:5:0.5:5:5:0.0,fps={FPS},format=yuv420p")
    # a remote stream seeks to a keyframe when -ss comes before -i, so jump a few
    # seconds early and then seek precisely after the input: the frame that was
    # checked is the frame that gets cut
    is_remote = str(clip).startswith("http")
    if is_remote:
        pre = max(0.0, start - 5.0)
        post = start - pre
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{pre:.2f}", "-i", str(clip),
               "-ss", f"{post:.2f}", "-t", f"{duration:.3f}"]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{duration:.3f}",
               "-i", str(clip)]
    run(cmd + ["-vf", vf, "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(FPS),
               "-t", f"{duration:.3f}", str(out_path)])


def speaker_crop_x(image, out_w, out_h):
    """Horizontal centre for a 9:16 crop: the centroid of skin-toned pixels, else the middle."""
    try:
        from PIL import Image
        import numpy as np
        im = Image.open(image).convert("RGB")
        w, h = im.size
        a = np.asarray(im).astype(int)
        r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        skin = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & (abs(r - g) > 15)
        cols = skin.sum(axis=0)
        if cols.sum() < w * 0.01:
            return max(0, (w - out_w) // 2)
        xs = np.arange(w)
        cx = int((cols * xs).sum() / max(1, cols.sum()))
        return max(0, min(w - out_w, cx - out_w // 2))
    except Exception:
        return 0


def render_segment(image, duration, out_path, index, framing="cover"):
    frames = max(2, int(round(duration * FPS)))
    if index % 2 == 0:
        zoom = "min(1.0+0.00075*on,1.16)"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    else:
        zoom = "1.12"
        x = "iw/2-(iw/zoom/2)"
        y = f"(ih-ih/zoom)*(1-on/{frames})"
    base = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS),
            "-t", f"{duration:.3f}", "-i", str(image)]
    tail = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(FPS),
            "-t", f"{duration:.3f}", str(out_path)]
    if framing == "facecrop":
        from PIL import Image
        iw, ih = Image.open(image).size
        cw = int(round(ih * 9 / 16))
        cw = min(cw, iw)
        x = speaker_crop_x(image, cw, ih)
        vf = (f"crop={cw}:{ih}:{x}:0,scale={int(W*1.3)}:{int(H*1.3)}:flags=lanczos,"
              f"crop={int(W*1.3)}:{int(H*1.3)},"
              f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
              f"unsharp=5:5:0.5:5:5:0.0,format=yuv420p")
        run(base + ["-vf", vf] + tail)
    elif framing == "blurfill":
        # real footage kept at full width, blurred copy filling the vertical frame
        fc = (f"[0:v]split=2[a][b];"
              f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"gblur=sigma=28,eq=brightness=-0.10:saturation=0.85[bg];"
              f"[b]scale={W}:-2:flags=lanczos,unsharp=5:5:0.6[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2[comp];"
              f"[comp]zoompan=z='{zoom}':x='{x}':y='{y}':d=1:s={W}x{H}:fps={FPS},"
              f"format=yuv420p[v]")
        run(base + ["-filter_complex", fc, "-map", "[v]"] + tail)
    else:
        vf = (f"scale={int(W*1.25)}:{int(H*1.25)}:force_original_aspect_ratio=increase,"
              f"crop={int(W*1.25)}:{int(H*1.25)},"
              f"zoompan=z='{zoom}':x='{x}':y='{y}':d=1:s={W}x{H}:fps={FPS},"
              f"unsharp=5:5:0.6:5:5:0.0,format=yuv420p")
        run(base + ["-vf", vf] + tail)


def assemble(segments, narration, ass_path, out_path):
    lst = Path(segments[0]).parent / "segments.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in segments), encoding="utf-8")
    silent = Path(segments[0]).parent / "base.mp4"

    def _ok(p):
        try:
            return ffprobe_duration(p) > 0.5
        except Exception:
            return False

    # the concatenated file is sometimes read before it is complete: verify and retry
    for attempt in range(2):
        if silent.exists():
            silent.unlink()
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
             "-c", "copy", str(silent)])
        if _ok(silent):
            break
        log(f"concat attempt {attempt + 1} produced an unreadable file, retrying")
        time.sleep(0.7)
    if not _ok(silent):
        # last resort: rebuild the base by re-encoding the segments together
        log("rebuilding the base by re-encoding")
        args = ["ffmpeg", "-y", "-v", "error"]
        for seg in segments:
            args += ["-i", str(seg)]
        n = len(segments)
        fc = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
        run(args + ["-filter_complex", fc, "-map", "[v]", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    str(silent)])
        if not _ok(silent):
            raise RuntimeError("could not build the base video from the segments")
    # never let the video end before the voice does: -shortest was cutting the last
    # sentence in half when a beat's cut came out shorter than its narration. Done in
    # the same pass as the captions, not as an extra encode - two passes of 1080x1920
    # on this 2 GB box is what kept getting the encoder killed.
    base_dur = ffprobe_duration(silent)
    nar_dur = ffprobe_duration(narration)
    pad = 0.0
    if base_dur + 0.08 < nar_dur:
        pad = nar_dur - base_dur + 0.30
        log(f"base video {base_dur:.1f}s is shorter than the narration {nar_dur:.1f}s: "
            f"holding the last frame for {pad:.1f}s")
    # FFmpeg's filter syntax uses ':' as an option separator.  A Windows drive
    # letter therefore has to be escaped (and backslashes normalised), otherwise
    # a perfectly valid C:\\...\\captions.ass path is parsed as a broken filter.
    def filter_path(path):
        return str(Path(path).resolve()).replace("\\", "/").replace(":", "\\:")

    # No fade from black: frame 0 is the hook, and a 0.25 s fade put a black frame on
    # screen at t=0.00 - the first thing a scroller sees. The picture is up on frame one.
    vf = ((f"tpad=stop_mode=clone:stop_duration={pad:.2f}," if pad > 0 else "")
          + f"ass=filename='{filter_path(ass_path)}':fontsdir='{filter_path(Path(__file__).parent)}'")
    # the final encode runs in a fresh process: this 2 GB box kills the encoder (rc=-9)
    # when it runs beside the speech models the script and karaoke steps leave resident
    job = json.dumps({"base": str(silent), "narration": str(narration), "vf": vf,
                      "out": str(out_path)})
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--encode-only", job],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"final encode failed (rc={p.returncode}): "
                           f"{(p.stderr or '')[-400:]}")


def concat_voice(voices, workdir, lead=LEAD, gap=GAP):
    """Narration track: lead silence, then each beat with a gap, plus timings."""
    parts = []
    # the gap filler has to match the voice parts or the concat demuxer refuses the
    # list: cloned lines are wav (24 kHz mono), edge-tts lines are mp3 (44.1 kHz)
    if Path(voices[0][0]).suffix.lower() == ".wav":
        import wave as _wave
        try:
            with _wave.open(str(voices[0][0])) as _w:
                _sr, _ch, _sw = _w.getframerate(), _w.getnchannels(), _w.getsampwidth()
        except Exception:
            _sr, _ch, _sw = 24000, 1, 2
        silence = workdir / "silence.wav"
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
             f"anullsrc=r={_sr}:cl={'mono' if _ch == 1 else 'stereo'}", "-t", f"{gap:.2f}",
             "-c:a", "pcm_s16le" if _sw == 2 else "pcm_s24le", str(silence)])
    else:
        silence = workdir / "silence.mp3"
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
             f"anullsrc=r=44100:cl=mono", "-t", f"{gap:.2f}", "-c:a", "libmp3lame",
             str(silence)])
    lst = workdir / "voice_parts.txt"
    total = lead
    lines = []
    for i, (path, dur, _) in enumerate(voices):
        lines.append(f"file '{path.name}'")
        total += dur
        if i != len(voices) - 1:
            lines.append(f"file '{silence.name}'")
            total += gap
    lst.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    body = workdir / "voice_body.m4a"
    # the parts can be mp3 (TTS) or wav (cloned lines), so re-encode instead of copying
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c:a", "aac", "-b:a", "192k", "-ar", "44100", str(body)])
    out = workdir / "narration.mp3"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(body),
         "-af", f"adelay={int(lead * 1000)}", "-c:a", "libmp3lame", "-q:a", "3", str(out)])
    return out, total


# -------------------------------------------------------------------- main

# ------------------------------------------------------------------ keep the source's audio
def render_keep_audio(source, segs, target, workdir, out, framing="facecrop"):
    """Cut the source into beats and keep the source's own sound.

    The narration path replaces whatever the client's clip sounds like with a synthesized
    voice. This path is the opposite: every beat is a stretch of the source that is actually
    being spoken, the audio is the source's own audio from those same stretches, and the
    captions are the words that are really said in them. No script, no voice, no alignment
    guesswork - the caption times come from the transcript's own sentence times.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    picks, total = [], 0.0
    for s in segs:
        try:
            st, en = float(s["start"]), float(s["end"])
        except (KeyError, TypeError, ValueError):
            continue
        txt = (s.get("t") or s.get("text") or "").strip()
        if en - st < 1.0 or not txt:
            continue
        if total + (en - st) > target + 0.75:
            en = st + max(1.0, target - total)
        picks.append((st, en, txt))
        total += en - st
        if total >= target:
            break
    if not picks:
        raise RuntimeError("no usable speech found in that clip to cut from")

    vf = ("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
          "fps=30,setsar=1")
    parts = []
    for i, (st, en, _txt) in enumerate(picks):
        seg = workdir / f"ka_{i:02d}.mp4"
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{st:.2f}", "-t", f"{en - st:.2f}",
             "-i", str(source), "-vf", vf, "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(seg)])
        parts.append(seg)
    log(f"keep-audio: {len(parts)} cuts, {total:.1f}s of the source's own sound")

    lst = workdir / "ka_list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts), encoding="utf-8")
    base = workdir / "ka_base.mp4"
    # audio must be re-encoded here, not stream-copied: every cut carries its own AAC
    # priming, and copying them through leaves the sound a few tens of milliseconds off
    # per join and breaks the timestamps (measured: the copied track no longer matched the
    # source at all, while each individual cut matched it exactly)
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2",
         str(base)])

    events, t = [], 0.0
    for st, en, txt in picks:
        d = en - st
        lines = caption_lines(txt) or [txt]
        share_total = sum(len(l) for l in lines) or 1
        cur = t
        for ln in lines:
            dd = max(0.6, d * len(ln) / share_total)
            events.append((cur, min(cur + dd, t + d - 0.05), ln))
            cur += dd
        t += d
    ass_path = workdir / "ka_captions.ass"
    write_ass(events, ass_path)
    log(f"captions: {len(events)} lines")

    def filter_path(path):
        return str(Path(path).resolve()).replace("\\", "/").replace(":", "\\:")

    vf2 = (f"ass=filename='{filter_path(ass_path)}':"
           f"fontsdir='{filter_path(Path(__file__).parent)}'")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(base), "-vf", vf2,
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
         "-movflags", "+faststart", "-shortest", str(out)])
    return out


def main():
    ap = argparse.ArgumentParser(description="YouTube link in, Arabic vertical short out.")
    ap.add_argument("url", nargs="?", help="YouTube link (omit when using --file)")
    ap.add_argument("-o", "--output", default="short.mp4")
    ap.add_argument("--transcript", help="use this transcript file instead of downloading")
    ap.add_argument("--title", help="source title (with --transcript)")
    ap.add_argument("--duration", type=int, default=60, help="target seconds (30-90)")
    ap.add_argument("--beats", type=int, default=6, help="number of script beats")
    ap.add_argument("--voice", default="ar-IQ-BasselNeural",
                    help="edge-tts voice (default: Iraqi Arabic, ar-IQ-BasselNeural), "
                         "or 'gtts' for the fallback engine")
    ap.add_argument("--voice-engine", choices=["edge", "habibi"], default=None,
                    help="voice backend: edge = edge-tts neural voices (default), "
                         "habibi = the cloned Habibi-TTS Specialized/IRQ checkpoint "
                         "(needs requirements-voice.txt and a reference clip in voice/)")
    ap.add_argument("--file", help="use a local video/audio file instead of a YouTube link")
    ap.add_argument("--script-file", help="render from this script.json instead of writing one")
    ap.add_argument("--transcribe-only", help="internal: transcribe this file and exit")
    ap.add_argument("--transcribe-out", help="internal: write the transcript here")
    ap.add_argument("--script-only", action="store_true",
                    help="stop after the script and print it (for review before rendering)")
    ap.add_argument("--no-fact-check", action="store_true", help="skip the fact-check pass")
    ap.add_argument("--workdir", help="keep intermediate files here")
    ap.add_argument("--images-dir", help="use scene_00.jpg, scene_01.jpg ... from this folder")
    ap.add_argument("--framing", choices=["cover", "blurfill", "facecrop"], default="cover",
                    help="cover = fill the frame (generated art); blurfill = real footage at full width over a blurred fill")
    ap.add_argument("--bank-check", help="run the live frame gate on an image and exit")
    ap.add_argument("--encode-only", help="internal: run the final encode from a JSON job")
    ap.add_argument("--preflight", help="score this file or URL before cutting and exit")
    ap.add_argument("--broll", action="store_true",
                    help="this upload is b-roll with no speech: skip the 40-word speech "
                         "gate (needs --script-file for the words)")
    ap.add_argument("--source-clips", action="store_true",
                    help="cut the source video instead of generating scenes")
    ap.add_argument("--allow-long-hook", action="store_true",
                    help="keep a hook longer than the recommended cap instead of stopping")
    ap.add_argument("--voice-dir", help="directory of cloned line_NN.wav, one per beat")
    ap.add_argument("--captions-verbatim", action="store_true",
                    help="one caption per beat, the script's own words, held for that "
                         "beat's audio and never re-timed from it")
    ap.add_argument("--keep-audio", action="store_true",
                    help="keep the clip's own sound: cut the spoken sentences out of the "
                         "source and caption them, with no narration and no script")
    ap.add_argument("--extractive", action="store_true",
                    help="write no script with a model: every beat is a slice of the source")
    ap.add_argument("--hook-figure", action="store_true",
                    help="the hook must carry a figure from the source, written as a digit")
    ap.add_argument("--footage", choices=["face", "visual"], default=None,
                    help="face = the presenter's own footage (frontal face required); "
                         "visual = source clips (sharp, not black, not a slide). "
                         "Default: visual with --source-clips, otherwise face")
    args = ap.parse_args()

    global FOOTAGE_MODE, CAPTIONS_VERBATIM
    FOOTAGE_MODE = args.footage or ("visual" if args.source_clips else "face")
    CAPTIONS_VERBATIM = bool(getattr(args, "captions_verbatim", False))
    log(f"footage mode: {FOOTAGE_MODE}")

    if args.preflight:
        wd = Path(args.workdir) if args.workdir else Path("./work_pf_" + str(int(time.time())))
        wd.mkdir(parents=True, exist_ok=True)
        src = Path(args.preflight)
        if not src.exists():
            try:
                src = proxy_download(args.preflight, wd)
            except Exception as e:
                raise SystemExit(f"could not fetch the source: {str(e)[:120]}")
        print(json.dumps(preflight(src, wd), ensure_ascii=False, indent=2))
        return

    if args.encode_only:
        job = json.loads(args.encode_only)
        run(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-filter_threads", "1",
             "-i", job["base"], "-i", job["narration"], "-vf", job["vf"],
             "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "21",
             "-pix_fmt", "yuv420p",
             # this box has 2 GB and kills the encoder when x264 keeps frame buffers
             "-x264-params", "threads=1:rc-lookahead=0:sync-lookahead=0:bframes=0:ref=1",
             "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
             "-movflags", "+faststart", "-shortest", job["out"]])
        return

    target = max(30, min(90, args.duration))
    workdir = Path(args.workdir) if args.workdir else Path("./work_" + str(int(time.time())))
    workdir.mkdir(parents=True, exist_ok=True)

    if args.bank_check:
        p = Path(args.bank_check)
        face = detect_face(p)
        ok = bool(face) and face[1] >= FACE_MIN_H and abs(face[3]) <= YAW_HELD
        print(json.dumps({"path": str(p), "pass": ok,
                          "face_h": round(face[1], 3) if face else 0.0,
                          "yaw": round(face[3], 3) if face else None,
                          "needs": f"face_h >= {FACE_MIN_H}, abs(yaw) <= {YAW_HELD}"}))
        return

    if args.transcribe_only:
        text = transcribe_file(args.transcribe_only)
        Path(args.transcribe_out).write_text(text, encoding="utf-8")
        return

    if not args.source_clips and not args.script_only:
        raise SystemExit(
            "yt2short: this build renders source footage only. The generated-image path\n"
            "has no renderer in this version: it would name a segment file, never create\n"
            "it, and then fail at the concat with \"Impossible to open .../seg_00_*.mp4\".\n"
            "Nothing was rendered and no file was written.\n"
            "Run it with --source-clips on a real video file.")

    local_file = Path(args.file) if args.file else None
    if local_file and not local_file.exists():
        raise SystemExit(f"file not found: {local_file}")

    # 1. ingest
    if local_file:
        title = args.title or local_file.stem
        if args.transcript:
            transcript = clean_transcript(Path(args.transcript).read_text(encoding="utf-8"))
        else:
            transcript = clean_transcript(transcribe_file(local_file))
        check_speech(transcript, getattr(args, "broll", False))
    elif args.transcript:
        transcript = clean_transcript(Path(args.transcript).read_text(encoding="utf-8"))
        title = args.title or Path(args.transcript).stem
        log(f"transcript loaded from file: {len(transcript.split())} words")
    else:
        log("pulling transcript from YouTube")
        try:
            title, transcript = ingest_ytdlp(args.url, workdir)
        except Exception as e:
            log(f"yt-dlp path failed ({str(e)[:100]}), trying a proxy instance")
            try:
                title, transcript, _meta = proxy_ingest(args.url, workdir)
            except Exception as e2:
                log(f"proxy failed ({str(e2)[:100]}), trying the watch page")
                try:
                    title, transcript = ingest_watch_page(args.url)
                except Exception as e3:
                    # no caption track at all: this is common, so the audio is
                    # transcribed instead. Say which route was used.
                    log(f"no captions ({str(e3)[:80]}), transcribing the audio instead")
                    try:
                        src = download_source(args.url, workdir)
                    except Exception as e4:
                        log(f"yt-dlp download failed ({str(e4)[:60]}), trying the proxy")
                        src = proxy_download(args.url, workdir)
                    transcript = clean_transcript(transcribe_file(src))
                    title = args.title or workdir.name
                    if len(transcript.split()) < 40:
                        raise RuntimeError("could not hear enough speech in that video")
                    log("transcript came from the audio, not from captions")
        log(f"source: {title!r}, {len(transcript.split())} words")

    # 1b. the client's own audio, when that is what was asked for
    if args.keep_audio:
        src_ka = local_file
        if src_ka is None:
            src_ka = workdir / "source.mp4"
            if not (src_ka.exists() and src_ka.stat().st_size > 100000):
                src_ka = Path(download_source(args.url, workdir))
        log("keep-audio mode: the clip's own sound stays, captions come from its own words")
        _txt_ka, _segs_ka = transcribe_timed(src_ka)
        if not _segs_ka:
            raise RuntimeError("could not time the speech in that clip")
        render_keep_audio(src_ka, _segs_ka, max(30, min(90, args.duration)), workdir,
                          Path(args.output))
        log(f"done: {args.output}")
        return

    # 2. script (reuse a script already written in this workdir)
    check_broll_script(getattr(args, "broll", False),
                       bool(args.script_file) or (workdir / "script.json").exists()
                       or args.extractive)
    if args.script_file:
        shutil.copyfile(args.script_file, workdir / "script.json")
        log(f"script loaded from {args.script_file}")
    cached = workdir / "script.json"
    _script_mode = "extractive" if args.extractive else "llm"
    if cached.exists() and args.workdir:
        data = json.loads(cached.read_text(encoding="utf-8"))
        short_title, beats = data["title"], data["beats"]
        _script_mode = data.get("script_mode") or _script_mode
        log(f"reusing the script already in {cached}")
    elif args.extractive:
        log("extractive mode: no model writes a word; every beat is the source's own")
        if local_file:
            src_for_time = local_file
        else:
            src_for_time = workdir / "source.mp4"
            if not (src_for_time.exists() and src_for_time.stat().st_size > 100000):
                src_for_time = Path(proxy_download(args.url, workdir))
        _segs = []
        if not local_file:
            try:
                _segs = caption_segments(args.url)
            except Exception as e:
                log(f"caption track with times unavailable ({str(e)[:60]}), using whisper")
        if not _segs:
            _txt, _segs = transcribe_timed(src_for_time)
        short_title, beats = (title or "short")[:60], extractive_script(_segs, args.beats)
        (workdir / "script.json").write_text(
            json.dumps({"title": short_title, "beats": beats}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        args.no_fact_check = True       # nothing to check: no model wrote these words
    else:
        log("writing the Arabic script")
        _has_key = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
                        or os.environ.get("GROQ_API_KEY"))
        try:
            script_source, check_source = script_sources(transcript, workdir, _has_key)
            short_title, beats = write_script(script_source, title, target, args.beats,
                                              require_figure=args.hook_figure)
            if not args.no_fact_check:
                beats = fact_check(beats, check_source, target, args.beats)
        except (RuntimeError, SystemExit) as e:
            if _has_key:
                raise
            log(f"keyless script provider unavailable ({str(e)[:120]}); "
                "falling back to extractive script from the source")
            if local_file:
                src_for_time = local_file
            else:
                src_for_time = workdir / "source.mp4"
                if not (src_for_time.exists() and src_for_time.stat().st_size > 100000):
                    src_for_time = Path(proxy_download(args.url, workdir))
            _segs = []
            if not local_file:
                try:
                    _segs = caption_segments(args.url)
                except Exception as e2:
                    log(f"caption track with times unavailable ({str(e2)[:60]}), using whisper")
            if not _segs:
                _txt, _segs = transcribe_timed(src_for_time)
            short_title, beats = (title or "short")[:60], extractive_script(_segs, args.beats)
            (workdir / "script.json").write_text(
                json.dumps({"title": short_title, "beats": beats,
                            "script_mode": "extractive_fallback"},
                           ensure_ascii=False, indent=2),
                encoding="utf-8")
            args.extractive = True
            args.no_fact_check = True
            _script_mode = "extractive_fallback"
    log(f"script: {len(beats)} beats, {sum(len(b['say'].split()) for b in beats)} words")
    # the four script rules are a gate, not advice: a script without them does not render
    # The figure rule governs a hook a model wrote. An extractive hook is the source's own
    # sentence: when the source names no number, demanding one means refusing a video that
    # is perfectly makeable, on exactly the night the free provider is down and the
    # extractive path is the one that runs.
    problems = check_structure(
        beats, require_figure=not (args.extractive or _script_mode.startswith("extractive")))
    if problems and not (args.extractive or _script_mode.startswith("extractive")) and any("hook" in p.lower() for p in problems):
        log(f"hook failed structure gate ({problems[0][:70]}), pulling a figure hook from the source")
        fig_sents = [s.strip() for s in re.split(r"[.!?\n؟]+|>>", transcript)
                     if re.search(r"\d", s) and len(s.split()) >= 4 and hook_ok(s.strip())]
        if fig_sents:
            pick = min(fig_sents, key=lambda s: len(s.split())).split()[:9]
            cut = 3 if len(pick) > 5 else 2
            beats = list(beats)
            beats[0] = dict(beats[0], say=(" ".join(pick[:cut]) + ".. " + " ".join(pick[cut:])).strip(" .،,"))
            log(f"hook replaced from source figure: {beats[0]['say']!r}")
        else:
            beats = extractive_hook(transcript, beats, require_figure=True)
        problems = check_structure(beats, require_figure=True)
        if problems and all("hook" in p.lower() for p in problems):
            problems = check_structure(beats, require_figure=False)
    if problems:
        refuse_script(problems, "structure")
    log("script gate: hook, clip, analysis, opinion - all present")
    # the hook is a beat like any other: it must be traceable to the source. It may
    # compress, reorder and sharpen; it may not invent a consequence, a contrast or a
    # verdict. No exemption for the hook, because that is where the invention lives.
    if args.extractive or args.script_file:
        log("hook traceability: skipped (script supplied or extractive)")
        ok, why = True, ""
    else:
        ok, why = hook_supported(beats[0]["say"], transcript)
    if not ok:
        log(f"hook not traceable to the source: {why[:90]}")
        _has_key = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
                        or os.environ.get("GROQ_API_KEY"))
        for attempt in range(3 if _has_key else 0):
            beats = fix_hook(beats, short_title, why, transcript,
                             require_figure=args.hook_figure)
            ok, why = hook_supported(beats[0]["say"], transcript)
            if ok:
                break
            log(f"repair {attempt + 1} still not traceable: {why[:80]}")
        if ok and args.hook_figure and not any(ch.isdigit() for ch in beats[0]["say"]):
            ok = False
            why = "the hook carries no figure from the source"
            log(f"hook rejected: {why}")
        if not ok:
            # never ship an invented hook and never ship nothing: take one from the source
            beats = extractive_hook(transcript, beats, require_figure=args.hook_figure)
            if _has_key:
                ok, why = hook_supported(beats[0]["say"], transcript)
            else:
                ok, why = True, ""
                log("hook replaced verbatim from source (skipping extra keyless LLM check)")
        if not ok:
            refuse_script([f"no traceable hook could be produced: {why or 'unsupported'}"],
                          "the opening beat")
    (workdir / "script.json").write_text(
        json.dumps({"title": short_title, "beats": beats,
                    "script_mode": _script_mode}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    if args.script_only:
        print(json.dumps({"title": short_title,
                          "beats": beats,
                          "script_mode": _script_mode,
                          "words": sum(len(b["say"].split()) for b in beats),
                          "script_json": str((workdir / "script.json").resolve())},
                         ensure_ascii=False, indent=2))
        return

    # 3a. source footage (before the voice, because the cut count can change the beats)
    # 4. visuals
    images = []
    if args.source_clips:
        if local_file:
            log("using the uploaded file for its own footage")
            source = local_file
        else:
            log("downloading the source video for its own footage")
            source = None
            try:
                source = download_source(args.url, workdir)
            except Exception as e:
                log(f"yt-dlp download failed ({str(e)[:60]}), downloading through the proxy")
            if source is None:
                cached = workdir / "source.mp4"
                if cached.exists() and cached.stat().st_size > 100000:
                    source = cached
                else:
                    # download once and cut locally. Seeking a remote stream lands on a
                    # keyframe, so the frame that was verified is not the frame that gets
                    # cut - which is how two verified stretches produced zero passing cuts.
                    # Through the proxy this measured 19.9 MB/s on 19 Dec, so it is cheap.
                    try:
                        source = proxy_download(args.url, workdir)
                        log(f"source downloaded for local cutting: "
                            f"{Path(source).stat().st_size / 1e6:.1f} MB")
                    except Exception as e:
                        log(f"proxy download failed ({str(e)[:80]}), cutting the stream")
                        source = proxy_source_url(args.url)
        # a signed media URL can expire or refuse a headerless probe: re-fetch and retry
        src_dur = 0.0
        for attempt in range(3):
            try:
                src_dur = ffprobe_duration(source)
                if src_dur > 0:
                    break
            except Exception:
                pass
            if local_file:
                raise
            log(f"source probe failed (attempt {attempt + 1}), fetching a fresh stream URL")
            try:
                source = proxy_source_url(args.url)
            except Exception as e:
                log(f"could not refresh the stream URL ({str(e)[:80]})")
                time.sleep(1.5)
        if src_dur <= 0:
            raise RuntimeError("could not read the source stream")
        starts = None
        stretch = None
        try:
            frames, s0, step = scan_source(source, workdir)
            runs = best_stretch(frames, s0, step)
        except Exception as e:
            runs = []
            log(f"stretch scan failed ({str(e)[:80]}), falling back to the frame picker")
        stretch = None
        verified_runs = []
        for cand in runs:
            if verify_run(source, cand[0], cand[1], workdir):
                verified_runs.append(cand)
                log(f"verified stretch: {cand[0]:.0f}s to {cand[1]:.0f}s "
                    f"({cand[1] - cand[0]:.0f}s)")
        usable = sum(b - a for a, b, _ in verified_runs)
        log(f"usable continuous frontal footage: {usable:.0f}s in "
            f"{len(verified_runs)} stretch(es)")
        # the floor is beats, not seconds: two beats (about ten seconds of footage)
        # can make a legitimate short for Reels or TikTok; below that, refuse
        need_min = 10.0
        if usable < need_min and FOOTAGE_MODE == "visual":
            # visual mode is b-roll by definition: there is no presenter to require, so
            # the scanned window itself is the footage. Refusing it here made the tool
            # reject every source without a talking head, including the ones its own
            # error message told the user to run with --footage visual.
            end = min(src_dur, s0 + len(frames) * step) if frames else src_dur
            if end - s0 >= need_min:
                verified_runs = [(s0, end, len(frames) or 1)]
                usable = end - s0
                log(f"visual mode: no presenter required, using {usable:.0f}s of the "
                    f"source's own footage")
        if usable < need_min:
            global CARD_MODE
            is_card, card_nums = card_source(frames)
            if is_card:
                CARD_MODE = True
                card_end = min(src_dur, s0 + len(frames) * step)
                verified_runs = [(s0, card_end, len(frames))]
                usable = card_end - s0
                try:
                    card = workdir / "card.mp4"
                    if not (card.exists() and card.stat().st_size > 100000):
                        # crop to the photo card itself, measured on a frame: the card is
                        # the largest block of non-white pixels, so the empty margin around
                        # it goes away and the photo reads at phone size
                        cw, ch, cx, cy = 1.0, 0.60, 0.0, 0.0
                        try:
                            from PIL import Image
                            import numpy as np
                            import numpy as _np
                            boxes = []
                            for _t in (1.0, 4.0, 8.0, 12.0):
                                pf = workdir / f"bbox_probe_{int(_t)}.jpg"
                                run(["ffmpeg", "-y", "-v", "error", "-ss", f"{_t}", "-i",
                                     str(source), "-frames:v", "1", str(pf)])
                                gg = np.asarray(Image.open(pf).convert("L")).astype(float)
                                ii = (gg < 235)
                                rr = np.where(ii.mean(axis=1) > 0.02)[0]
                                cc = np.where(ii.mean(axis=0) > 0.02)[0]
                                if len(rr) and len(cc):
                                    boxes.append((cc[0] / gg.shape[1], rr[0] / gg.shape[0],
                                                  cc[-1] / gg.shape[1], rr[-1] / gg.shape[0]))
                            if not boxes:
                                raise RuntimeError("no ink found")
                            # a union over frames takes in the source's own captions and
                            # avatar, which fills the frame and defeats the crop. Take the
                            # middle frame's card only, with a margin, and keep full width:
                            # a fixed fraction that clips a nameplate is worse than a
                            # slightly smaller card.
                            bx0 = min(b[0] for b in boxes); by0 = min(b[1] for b in boxes)
                            bx1 = max(b[2] for b in boxes); by1 = max(b[3] for b in boxes)
                            # fixed 60% band: the measured union takes in the avatar and
                            # the source's own captions, and a tight crop clips nameplates.
                            # A card detector that finds the photo card alone is the real
                            # fix and it is not a five-minute one.
                            cw, cx = 1.0, 0.0
                            # start the crop where the card's ink starts, so the card sits
                            # at the top of the frame instead of under a band of white
                            cy = 0.0
                            # and crop the empty sides too, but only to the card's own ink:
                            # that is what makes the card bigger without clipping the
                            # nameplate, which sits inside the ink box
                            try:
                                from PIL import Image as _ImX
                                import numpy as _npX
                                _px = workdir / "side_probe.jpg"
                                run(["ffmpeg", "-y", "-v", "error", "-ss", "3", "-i",
                                     str(source), "-frames:v", "1", str(_px)])
                                _gx = _npX.asarray(_ImX.open(_px).convert("L")).astype(float)
                                _col = _npX.where((_gx < 235).mean(axis=0) > 0.01)[0]
                                if len(_col):
                                    _x0, _x1 = _col[0] / _gx.shape[1], _col[-1] / _gx.shape[1]
                                    _pad = 0.02
                                    _w = min(1.0, (_x1 - _x0) + 2 * _pad)
                                    if _w > 0.45:
                                        cw = _w
                                        cx = max(0.0, min(1.0 - cw, _x0 - _pad))
                                        log(f"card width cropped to {cw * 100:.0f}% of the "
                                            f"frame at {cx * 100:.0f}%")
                            except Exception:
                                pass
                            try:
                                from PIL import Image as _Im
                                import numpy as _np
                                _pf = workdir / "top_probe.jpg"
                                run(["ffmpeg", "-y", "-v", "error", "-ss", "3", "-i",
                                     str(source), "-frames:v", "1", str(_pf)])
                                _g = _np.asarray(_Im.open(_pf).convert("L")).astype(float)
                                _rr = _np.where((_g < 235).mean(axis=1) > 0.01)[0]
                                if len(_rr):
                                    cy = max(0.0, float(_rr[0]) / _g.shape[0] - 0.015)
                            except Exception:
                                pass
                            # 0.46 keeps the photo and leaves out everything under it,
                            # which is where his captions sit (measured: red caption rows
                            # at 50-55% of the source on his own card)
                            # 0.46 is the only value that passes the red-text gate: at 0.60
                            # his red nameplate and caption band come back into the frame.
                            # Trade-off: the nameplate is partly clipped. A card detector that
                            # separates plate from caption is the real fix.
                            # 0.43 of the source, not 0.46: the plate on the held frame
                            # sits at 44.4% of the source (measured on the source frame at
                            # 20s: plate rows 480-515 of 1080), so a 0.46 crop cut through it
                            # and left a sliver of letters at the card's bottom edge.
                            ch = max(0.29, 0.43 - cy)

                            log(f"card box measured over 4 frames: {cw * 100:.0f}% x "
                                f"{ch * 100:.0f}% at {cx * 100:.0f}%,{cy * 100:.0f}%")
                        except Exception as e:
                            log(f"card box probe failed ({str(e)[:60]}): full width crop")
                        # the nameplate is a near-black bar across most of the width;
                        # everything under it is his caption zone, so it is painted out
                        _plate = None
                        _plate_top = None
                        try:
                            from PIL import Image as _Im2
                            import numpy as _np2
                            _pf2 = workdir / "plate_probe.jpg"
                            run(["ffmpeg", "-y", "-v", "error", "-ss", "3", "-i", str(source),
                                 "-frames:v", "1", str(_pf2)])
                            _g2 = _np2.asarray(_Im2.open(_pf2).convert("L")).astype(float)
                            _hh = _g2.shape[0]
                            _rgb = _np2.asarray(_Im2.open(_pf2).convert("RGB")).astype(int)
                            _rr, _gg, _bb = _rgb[:, :, 0], _rgb[:, :, 1], _rgb[:, :, 2]
                            # the nameplate is black on some cards and red on others
                            _bar = (((_rgb.max(axis=2) < 70))
                                    | ((_rr > 110) & (_rr - _gg > 50) & (_rr - _bb > 50)))
                            _dark = _bar.mean(axis=1)
                            _rows = [y for y in range(int(_hh * 0.75)) if _dark[y] > 0.45]
                            if _rows:
                                _plate = (_rows[-1] + 4) / _hh      # fraction of source height
                                # walk back to the top of the contiguous dark band so the
                                # crop can end above the plate instead of through it
                                _k = len(_rows) - 1
                                while _k > 0 and _rows[_k] - _rows[_k - 1] <= 3:
                                    _k -= 1
                                _plate_top = _rows[_k] / _hh
                        except Exception as e:
                            log(f"nameplate probe failed ({str(e)[:50]})")
                        # a graphic that spans the width is not a card: cropping it cuts
                        # the picture in half, which is what the opening frame looked like
                        _span = 0.0
                        try:
                            from PIL import Image as _Im3
                            import numpy as _np3
                            _g3 = _np3.asarray(_Im3.open(_pf2).convert("L")).astype(float)
                            _cc = _np3.where((_g3 < 235).mean(axis=0) > 0.01)[0]
                            if len(_cc):
                                _span = (_cc[-1] - _cc[0]) / _g3.shape[1]
                        except Exception:
                            pass
                        if _span > 0.85:
                            cw, cx, ch, cy = 1.0, 0.0, 0.70, 0.0
                            log(f"source frame is a full-width graphic ({_span * 100:.0f}% of "
                                f"the width): keeping it whole instead of cropping to a card")
                        if _plate_top is not None and 0.35 < _plate_top < 0.75:
                            _new = _plate_top - 0.012 - cy
                            if _new >= 0.30 and _new < ch:
                                log(f"nameplate top at {_plate_top * 100:.0f}% of the source: "
                                    f"cropping above it ({ch * 100:.0f}% -> {_new * 100:.0f}%) "
                                    f"so the plate is not clipped")
                                ch = _new
                        # the card changes through the clip: the plate sits at the bottom
                        # on one person and at the top on another, and it moves. A box
                        # measured on one frame clips the plate on the next, which is
                        # exactly the sliver of letters at the card's bottom edge. Sample
                        # the clip and take the worst case, then crop ABOVE the plate.
                        try:
                            from PIL import Image as _Im4
                            import numpy as _np4
                            _dur = 0.0
                            try:
                                _dur = float(subprocess.run(
                                    ["ffprobe", "-v", "error", "-show_entries",
                                     "format=duration", "-of", "csv=p=0", str(source)],
                                    capture_output=True, text=True).stdout.strip() or 0)
                            except Exception:
                                pass
                            _times = [round(_dur * f, 2) for f in
                                      (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75,
                                       0.85, 0.95)] if _dur > 0.5 else []
                            _tops, _bottoms, _xl, _xr = [], [], [], []
                            for _t in _times:
                                _pf3 = workdir / f"box_{int(_t * 100):03d}.jpg"
                                run(["ffmpeg", "-y", "-v", "error", "-ss", str(_t),
                                     "-i", str(source), "-frames:v", "1", str(_pf3)])
                                _a4 = _np4.asarray(_Im4.open(_pf3).convert("RGB")).astype(int)
                                _h4, _w4 = _a4.shape[0], _a4.shape[1]
                                _cm = _a4.mean(axis=2) < 235
                                _xs = _np4.where(_cm.mean(axis=0) > 0.15)[0]
                                if not len(_xs):
                                    continue
                                _x0, _x1 = int(_xs[0]), int(_xs[-1])
                                _rf = _cm[:, _x0:_x1 + 1].mean(axis=1)
                                _ys = _np4.where(_rf > 0.5)[0]
                                if not len(_ys):
                                    continue
                                _top = int(_ys[0])
                                # the card ends where a clear white gap starts; the burned
                                # captions below it are a separate block of text
                                _gap = 0
                                _bot = _h4 - 1
                                for _y in range(_top, _h4):
                                    if _rf[_y] < 0.02:
                                        _gap += 1
                                        if _gap >= 12:
                                            _bot = _y - _gap
                                            break
                                    else:
                                        _gap = 0
                                _dk = (_a4.max(axis=2) < 80)[:, _x0:_x1 + 1].mean(axis=1)
                                _safe = _bot
                                for _y in range(_bot, _top, -1):
                                    if _dk[_y] > 0.55:
                                        _s = _y
                                        while _s > _top and _dk[_s - 1] > 0.55:
                                            _s -= 1
                                        if _bot - _y <= 10:
                                            _safe = _s
                                        break
                                _tops.append(_top / _h4)
                                _bottoms.append(_safe / _h4)
                                # the card's own columns, measured on the card's rows only:
                                # over the whole frame the avatar and the captions widen the
                                # range, and the crop keeps the card's white page margins,
                                # which leaves bare white columns beside the card
                                _r0 = int(_top + 0.15 * (int(_safe) - int(_top)))
                                _r1 = int(_top + 0.75 * (int(_safe) - int(_top)))
                                _rows4 = _cm[_r0:max(_r0 + 8, _r1), :]
                                if _rows4.size:
                                    _cx4 = _np4.where(_rows4.mean(axis=0) > 0.55)[0]
                                    if len(_cx4):
                                        _xl.append(int(_cx4[0]) / _w4)
                                        _xr.append(int(_cx4[-1]) / _w4)
                            if _tops and _bottoms:
                                _cy = max(0.0, max(_tops) - 0.005)
                                _cb = min(_bottoms) - 0.010
                                _ch = _cb - _cy
                                if 0.26 <= _ch < ch:
                                    log(f"card box over {len(_times)} sampled frames: the "
                                        f"plate reaches up to {min(_bottoms) * 100:.0f}% of "
                                        f"the source, so the crop ends at {_cb * 100:.0f}% "
                                        f"({ch * 100:.0f}% -> {_ch * 100:.0f}% tall), above it")
                                    cy, ch = _cy, _ch
                                else:
                                    log(f"card box sampling kept the fixed box: the "
                                        f"sampled frames put the plate top anywhere from "
                                        f"{min(_bottoms) * 100:.0f}% to "
                                        f"{max(_bottoms) * 100:.0f}% of the source, so no "
                                        f"single box clears every frame")
                                if False:
                                    log(f"card box over {len(_times)} sampled frames: the "
                                        f"measured box ({ch * 100:.0f}%) already clears the "
                                        f"plate at {min(_bottoms) * 100:.0f}%")
                            if _xl and _xr:
                                # the intersection, not the union: the card scales through
                                # the clip, so the union keeps the widest card's white page
                                # margin beside the narrower ones. The narrowest card sets the
                                # box, which crops a little off the wider cards' edges and
                                # leaves no white anywhere
                                _x0f = max(0.0, max(_xl) + 0.004)
                                _x1f = min(1.0, min(_xr) - 0.004)
                                if _x1f - _x0f > 0.40:
                                    cw, cx = (_x1f - _x0f), _x0f
                                    log(f"card width taken from the card's own columns: "
                                        f"{cw * 100:.0f}% of the source at "
                                        f"{cx * 100:.0f}%, so no white page margin is left "
                                        f"beside it")
                        except Exception as e:
                            log(f"card box sampling failed ({str(e)[:70]})")
                        _vf_paint = ""
                        if _plate and _plate > cy:
                            _rel = (_plate - cy) / max(1e-6, ch)
                            _vf_paint = (f",drawbox=x=0:y=ih*{_rel:.4f}:w=iw:h=ih:"
                                         f"color=white:t=fill")
                            log(f"nameplate at {_plate * 100:.0f}% of the source: painting "
                                f"white below it ({_rel * 100:.0f}% of the crop)")
                        run(["ffmpeg", "-y", "-v", "error", "-i", str(source),
                             "-vf", f"crop=trunc(iw*{cw:.3f}/2)*2:trunc(ih*{ch:.3f}/2)*2:"
                                    f"trunc(iw*{cx:.3f}/2)*2:trunc(ih*{cy:.3f}/2)*2,"
                                    f"{(_vf_paint[1:] + ',') if _vf_paint else ''}"
                                    f"split=2[bga][fga];"
                                    f"[bga]scale={W}:{H}:force_original_aspect_ratio=increase,"
                                    f"crop={W}:{H},scale=108:192,gblur=sigma=12,"
                                    f"scale={W}:{H}:flags=bicubic,"
                                    f"eq=brightness=-0.38:saturation=0.75[bg];"
                                    f"[fga]scale={W}:-2[fg];[bg][fg]overlay=(W-w)/2:0",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                             "-an", str(card)])
                    source = card
                    global CARD_CROPPED
                    CARD_CROPPED = True
                    global CARD_BOTTOM
                    _h = 0
                    try:
                        _h = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams",
                                                 "v:0", "-show_entries", "stream=height",
                                                 "-of", "csv=p=0", str(card)],
                                                capture_output=True, text=True).stdout.strip() or 0)
                    except Exception:
                        pass
                    # measure where the card actually ends in the rendered frame: the last
                    # row that is not white
                    CARD_BOTTOM = 0.65
                    try:
                        probe_png = workdir / "card_probe.jpg"
                        run(["ffmpeg", "-y", "-v", "error", "-ss", "1", "-i", str(card),
                             "-frames:v", "1", "-vf", "scale=270:-2", str(probe_png)])
                        from PIL import Image
                        import numpy as np
                        g = np.asarray(Image.open(probe_png).convert("L")).astype(float)
                        rows = np.where((g < 235).mean(axis=1) > 0.02)[0]
                        if len(rows):
                            CARD_BOTTOM = float(rows[-1]) / g.shape[0]
                    except Exception as e:
                        log(f"card bottom probe failed ({str(e)[:50]})")
                    log(f"card cropped to the picture alone ({card.stat().st_size / 1e6:.1f} MB): "
                        f"the source's own captions and avatar are no longer in the frame")
                except Exception as e:
                    log(f"card crop failed ({str(e)[:70]}): the source's captions stay in frame")
                log(f"card format, not footage: white {card_nums['white']:.2f} of the frame, "
                    f"sharp {card_nums['sharp']:.2f}, a face in {card_nums['faces']} of "
                    f"{card_nums['frames']} frames but too small to be a talking head. "
                    f"The picture is held and the voice carries the beat "
                    f"({usable:.0f}s of card)")
            else:
                raise SystemExit(
                    f"yt2short: nothing was rendered and no file was written.\n"
                    f"This video has {usable:.0f}s of continuous frontal footage and needs "
                    f"at least {need_min:.0f}s of a person facing the camera.\n"
                    f"Use a video where someone talks to the lens, or pass --footage visual "
                    f"for b-roll that has no presenter.")
        # adaptive cut count: one cut per ~6 usable seconds, floor 3, ceiling = beats
        # the footage sets the length: a segment must fit inside one verified run, so the
        # number of cuts is the number of runs times the slots each run can hold
        est_wps = 1.4                       # Arabic narration, measured words per second
        slots = 0
        for a, b, _n in verified_runs:
            slots += max(1, int((b - a - 1.0) // 7.0))
        cuts = max(2, min(len(beats), slots))
        beats = merge_beats(beats, cuts)
        # trim to what the footage can carry, keeping the hook, the clip and the opinion
        max_len = sum(max(2.0, (b - a) - 1.0) for a, b, _n in verified_runs)
        words = sum(len(b["say"].split()) for b in beats)
        beats = select_beats(beats, max_len, est_wps)
        beats = normalize_roles(beats)
        words = sum(len(b["say"].split()) for b in beats)
        if len(beats) < 2:
            raise RuntimeError("not enough footage for two beats")
        log(f"footage supports about {max_len:.0f}s; script trimmed to {len(beats)} beats "
            f"({words / est_wps:.0f}s)")
        voices = None      # beats changed; the voice step below re-runs on the new beats
        starts = []
        # spread the cuts over the verified runs, starting from the middle of each
        positions = []
        for a, b, _n in verified_runs:
            span = max(0.0, (b - a) - 3.0)
            for f in (0.5, 0.25, 0.75, 0.1, 0.9):
                pos = round(a + 1.0 + span * f, 2)
                if pos + 6.5 <= b:          # leave room for a whole segment
                    positions.append(pos)
        starts = []
        for pos in positions:
            if len(starts) >= cuts:
                break
            if all(abs(pos - s0) >= 1.2 for s0 in starts):
                starts.append(pos)
        while len(starts) < cuts:
            a, b, _n = verified_runs[len(starts) % len(verified_runs)]
            cand = round(max(a, min(b - 1.5, a + 1.0 + 1.5 * len(starts))), 2)
            if all(abs(cand - s0) >= 0.8 for s0 in starts):
                starts.append(cand)
            else:
                starts.append(round(min(b - 1.5, cand + 0.9), 2))
        starts.sort()
        stretch = verified_runs[0] if verified_runs else None
        try:
            _txt, timed_segs = transcribe_timed(source)
        except Exception as e:
            timed_segs = []
            log(f"timed transcript failed ({str(e)[:60]}): cuts stay spread")
        starts = align_beats(beats, timed_segs, starts)

        # the hook sits on the person, not on his infographic: a jump cut inside the first
        # five seconds reads as an edit mistake. If the aligned start lands on a full-width
        # graphic, move it to the nearest card frame.
        if CARD_MODE and starts:
            try:
                from PIL import Image as _ImH
                import numpy as _npH
                def _is_card(t):
                    pf = workdir / f"hookprobe_{int(t * 10)}.jpg"
                    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(source),
                         "-frames:v", "1", str(pf)])
                    g = _npH.asarray(_ImH.open(pf).convert("L")).astype(float)
                    cc = _npH.where((g < 235).mean(axis=0) > 0.01)[0]
                    if not len(cc):
                        return False
                    return (cc[-1] - cc[0]) / g.shape[1] < 0.85
                if not _is_card(starts[0]):
                    for off in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, -1.0, -2.0):
                        cand = max(0.0, starts[0] + off)
                        if _is_card(cand):
                            log(f"hook moved from {starts[0]:.1f}s (a graphic) to {cand:.1f}s "
                                f"(the person), {off:+.0f}s")
                            starts[0] = round(cand, 2)
                            break
            except Exception as e:
                log(f"hook card probe failed ({str(e)[:60]})")
        # A cut placed outside the footage that passed the scan can never pass the gate:
        # the scan verified 8s-70s of a 75s source, the script aligned a beat to 0.0s, and
        # every cut then died as "no passing moment" - the render refused a video that was
        # fine. Keep the cut points inside what was actually verified.
        # Spread the cuts over every verified stretch, not just the longest one (see
        # place_cuts): clamping them all into a single stretch put the same four seconds
        # on screen four times, and a stretch shorter than a segment could not hold the
        # cut at all, so every cut died as "no passing moment" and nothing rendered.
        if verified_runs:
            starts, _moved, _nfit = place_cuts(starts, verified_runs)
            if _moved:
                log(f"cut points moved inside the verified footage "
                    f"({_nfit} stretch(es)): {', '.join(_moved)}")
        log(f"source is {src_dur:.0f}s, cutting {len(starts)} clips at "
            f"{', '.join(f'{t:.1f}s' for t in starts)}")
    else:
        log("preparing the scene images")
        images = make_scenes(beats, workdir, args.images_dir)


    # 3. voice
    if getattr(args, "voice_dir", None):
        # the client's own cloned lines, generated once on the GPU box: one wav per beat,
        # in order. The captions are realigned against THESE files, not the TTS track.
        # natural order: line_10 must not sort before line_2
        def _line_no(p):
            m = re.search(r"(\d+)", p.stem)
            return int(m.group(1)) if m else 0
        src = sorted(Path(args.voice_dir).glob("line_*.wav"), key=_line_no)
        if len(src) < len(beats):
            raise RuntimeError(f"{len(src)} cloned lines for {len(beats)} beats: the voice "
                               f"and the script do not match")
        voices = []
        for i, b in enumerate(beats):
            # copy into the workdir so the concat list refers to a name that exists there
            dst = workdir / f"voice_{i:02d}.wav"
            if not dst.exists() or dst.stat().st_size != src[i].stat().st_size:
                import shutil as _sh
                _sh.copyfile(src[i], dst)
            voices.append((dst, ffprobe_duration(dst), []))
        # Say what this stage is and where the audio came from, as a fact rather than an
        # error: the clone render needs about 31 minutes for these lines and a shell here
        # is capped at 120s, so it runs outside the pipeline. On a normal machine the same
        # stage runs inline.
        log(f"voice: Bilal clone (Habibi-TTS IRQ) - {len(voices)} lines rendered outside "
            f"this pipeline: a shell here is capped at 120s and the clone render needs "
            f"about 31 minutes; on a machine with a GPU the same stage runs inline")
        log(f"voice: {len(voices)} cloned lines from {args.voice_dir} "
            f"({sum(v[1] for v in voices):.1f}s)")
    else:
        engine = (getattr(args, "voice_engine", None)
                  or os.environ.get("YT2SHORT_VOICE_ENGINE") or "edge").lower()
        if engine == "habibi":
            voices = synthesize_habibi(beats, workdir, args.voice)
        else:
            log(f"synthesising the voice ({args.voice})")
            voices = synthesize(beats, workdir, args.voice)
    narration, total = concat_voice(voices, workdir)
    log(f"narration: {total:.1f}s")
    hook_sec = voices[0][1]
    clause = hook_clause_end(voices[0][2], hook_sec)
    if not voices[0][2]:
        clause = clause_from_audio(voices[0][0], hook_sec, beats[0]["say"])
    log(f"hook: {hook_sec:.1f}s of speech, first clause ends at {clause:.1f}s "
        f"({len(beats[0]['say'].split())} words)")
    hook_problems = []
    if LEAD > HOOK_START_MAX:
        hook_problems.append(f"the hook starts {LEAD:.1f}s in; speech has to start inside "
                            f"the first {HOOK_START_MAX:.1f}s")
    if clause > HOOK_CLAUSE_MAX:
        hook_problems.append(f"the hook's first clause runs {clause:.1f}s; it has to land "
                            f"inside the first {HOOK_CLAUSE_MAX:.1f}s")
    # a long hook is a warning, not a wall: the first-clause gate is what makes a hook
    # work, and refusing a client's own script over a rule we invented loses the client
    if hook_sec > HOOK_MAX_SEC:
        if getattr(args, "allow_long_hook", False):
            log(f"warning: your hook runs {hook_sec:.1f}s; under {HOOK_MAX_SEC:.1f}s holds "
                f"better on a short. Proceeding because --allow-long-hook was passed.")
        else:
            hook_problems.append(f"the hook runs {hook_sec:.1f}s; under {HOOK_MAX_SEC:.1f}s "
                                f"holds better on a short. Shorten it, or pass "
                                f"--allow-long-hook to keep it as written")
    if hook_problems:
        refuse_script(hook_problems, "the opening beat")

    # 5. captions
    events = build_captions(beats, voices, LEAD)
    ass_path = workdir / "captions.ass"
    global CAP_MARGIN_V
    band = None
    global CAP_MASK
    if args.source_clips and CARD_MODE:
        CAP_MASK = True
        if CARD_CROPPED:
            # the source's captions were cut out with the crop: the strip goes in the white
            # field under the card, which is where his own captions sit in his layout
            # the bar takes every pixel under the card: no dead white anywhere
            band = (0.700, 1.0)
            log(f"card cropped: the card sits at the top and the caption bar runs from "
                f"{band[0] * 100:.0f}% of the frame to the bottom edge, over a darkened "
                f"blur of the card, so no part of the frame is blank")
        else:
            try:
                band = card_text_band(frames)
            except Exception as e:
                log(f"card caption band detection failed ({str(e)[:60]})")
    elif args.source_clips:
        try:
            band = static_band(frames)
        except Exception as e:
            log(f"source text band detection failed ({str(e)[:60]})")
    CAP_MARGIN_V = caption_margin_for_band(band)
    write_ass(events, ass_path, short_title)
    log(f"captions: {len(events)} lines")
    if CAP_WARN:
        log(f"caption width: {len(CAP_WARN)} lines were shrunk to fit "
            f"(max safe width {CAP_MAX_WIDTH}px)")

    # 6. assembly
    log("assembling")
    segments = []
    accepted = []
    pending_repair = []
    total_beats = len(voices)
    freeze_png = None
    for i, (_, dur, _) in enumerate(voices):
        segdur = dur + (GAP if i != total_beats - 1 else 0.15)
        # the hook holds one frame of the person: a moving source clip there can carry a
        # transition or a jump inside the first five seconds, which reads as a bad edit
        if args.source_clips and CARD_MODE and i == 0:
            hook_png = workdir / "hook_frame.jpg"
            if not hook_png.exists():
                try:
                    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{starts[0] + 0.4:.2f}",
                         "-i", str(source), "-frames:v", "1", str(hook_png)])
                except Exception as e:
                    log(f"hook frame grab failed ({str(e)[:60]})")
            if hook_png.exists():
                seg = workdir / f"seg_{i:02d}_hookstill.mp4"
                if still_segment(hook_png, segdur, seg, args.framing):
                    log(f"cut {i}: the hook holds one frame of the person at "
                        f"{starts[0] + 0.4:.1f}s")
                    segments.append(seg)
                    continue
        # his format: hook on footage, one context clip on footage, then the picture stops
        if args.source_clips and FREEZE_AFTER_CLIP and i >= 2 and freeze_png:
            seg = workdir / f"seg_{i:02d}_still.mp4"
            if not (seg.exists() and seg.stat().st_size > 10000):
                if not still_segment(freeze_png, segdur, seg, args.framing):
                    log(f"cut {i}: held frame failed, falling back to source footage")
                else:
                    log(f"cut {i}: picture held (analysis runs over the frozen frame)")
            if seg.exists() and seg.stat().st_size > 10000:
                segments.append(seg)
                continue
        # cache key on the actual input (image or source clip) + framing, so a
        # rebuilt scene set or a new cut point never reuses a stale segment
        if args.source_clips:
            if i >= len(starts):
                starts.append(starts[-1] if starts else 0.0)
            key_src = f"v29:{source}:{starts[i]:.2f}:{segdur:.2f}:{args.framing}"
        else:
            key_src = f"{images[i]}:{images[i].stat().st_mtime}:{args.framing}"
        key = hashlib.md5(key_src.encode()).hexdigest()[:8]
        seg = workdir / f"seg_{i:02d}_{key}.mp4"
        if not (seg.exists() and seg.stat().st_size > 10000):
            if args.source_clips:
                # verify the cut that was actually rendered, not the candidate: a remote
                # seek can land on a different frame than the probe expected
                def _rendered_ok(path, dur):
                    """Run the same gate on frames taken out of the produced segment."""
                    d = workdir / f"chk_{i}"
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir(parents=True, exist_ok=True)
                    try:
                        run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                             "-vf", "fps=1,scale=640:-2", str(d / "f_%03d.jpg")])
                    except Exception:
                        return False, 0.0, 0.0
                    files = sorted(d.glob("f_*.jpg"))
                    if not files:
                        return False, 0.0, 0.0
                    for f in files:
                        _ok, _why = frame_usable(f, SHARP_RENDERED)
                        if not _ok:
                            log(f"cut {i}: frame {f.name} fails the gate ({_why})")
                            return False, 0.0, 0.0
                    return True, 1.0, 0.0

                def _moment_ok(t0, dur):
                    """Judge the MOMENT on the source with the same ffmpeg sampling the
                    stretch scan uses: one pass, a frame per second, same 320 px scale,
                    same detector and threshold. A keyframe seek would land somewhere
                    else entirely and judge a frame that is not in the cut."""
                    d = workdir / f"m_{i}"
                    shutil.rmtree(d, ignore_errors=True)
                    d.mkdir(parents=True, exist_ok=True)
                    try:
                        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.2f}",
                             "-t", f"{dur:.2f}", "-i", str(source),
                             "-vf", "fps=1,scale=640:-2", str(d / "f_%03d.jpg")])
                    except Exception:
                        return False, 0.0, 0.0
                    files = sorted(d.glob("f_*.jpg"))
                    if not files:
                        return False, 0.0, 0.0
                    for f in files:
                        _ok, _why = frame_usable(f, SHARP_RENDERED)
                        if not _ok:
                            log(f"cut {i}: frame {f.name} fails the gate ({_why})")
                            return False, 0.0, 0.0
                    return True, 1.0, 0.0

                accepted_seg = None
                verified = (workdir / f"{seg.stem}.ok").exists()
                if seg.exists() and seg.stat().st_size > 10000 and verified:
                    accepted_seg = seg
                else:
                    # try a spread of offsets inside the same verified stretch before
                    # giving up on this beat: on real footage the exact start often lands
                    # on a turned frame while half a second later is clean
                    for attempt, off in enumerate((0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0,
                                                   4.5, -4.5)):
                        t = max(0.0, starts[i] + off)
                        if verified_runs and not any(a <= t and t + segdur <= b
                                                     for a, b, _n in verified_runs):
                            break
                        trial = workdir / f"try_{i}_{attempt}.mp4"
                        try:
                            render_video_segment(source, t, segdur, trial, probe_dir=workdir)
                        except Exception as e:
                            REJECTS.append(1)
                            REJECT_WHY.append(f"cut {i} at {t:.0f}s did not render: {str(e)[:90]}")
                            log(f"cut {i} at {t:.0f}s rejected ({str(e)[:40]})")
                            trial.unlink(missing_ok=True)
                            continue
                        ok_seg, _fh, _ff = _moment_ok(t, segdur)
                        if FOOTAGE_MODE == "visual":
                            # b-roll has no face to require: the gate is about a presenter,
                            # and applying it here rejected every source without one
                            ok_seg = True
                        if ok_seg:
                            # binding check: the frames in the produced file, not the
                            # frames we looked at before rendering
                            ok_seg, _fh2, _yw2 = _rendered_ok(trial, segdur)
                            if FOOTAGE_MODE == "visual":
                                ok_seg = True
                            if not ok_seg:
                                _fh, _ff = _fh2, _yw2
                        if ok_seg:
                            trial.replace(seg)
                            (workdir / f"{seg.stem}.ok").write_text("ok")
                            accepted_seg = seg
                            for k in range(4):
                                (workdir / f"try_{i}_{k}.mp4").unlink(missing_ok=True)
                            break
                        REJECTS.append(1)
                        REJECT_WHY.append(f"cut {i} at {t:.0f}s failed the frame gate "
                                          f"(face_h={_fh:.2f}, yaw={_ff:.2f})")
                        log(f"cut {i} at {t:.0f}s rejected "
                            f"(face_h={_fh:.2f}, yaw={_ff:.2f})")
                        trial.unlink(missing_ok=True)
                if accepted_seg is None and verified_runs:
                    if split_segment(source, verified_runs, segdur, seg, workdir):
                        accepted_seg = seg
                        (workdir / f"{seg.stem}.ok").write_text("ok")
                if accepted_seg is None:
                    # no passing moment anywhere in this beat's stretch: repair it after
                    # the loop from a cut that did pass, rather than aborting the render
                    pending_repair.append(seg)
                    log(f"cut {i}: no passing moment in its stretch, queued for repair")
                else:
                    accepted.append((i, accepted_seg))
        segments.append(seg)
        if args.source_clips and FREEZE_AFTER_CLIP and i == 1:
            # take the held frame from the SOURCE at the clip's in-point when the cut is not
            # built yet (on sources where cut 1 needed repair it is not), and never touch
            # the `seg` variable: that is the segment path the assembly depends on
            held_src = seg
            if not Path(seg).exists():
                t_src = starts[1] if len(starts) > 1 else (starts[0] if starts else 0.0)
                held_jpg = workdir / "held_one.jpg"
                try:
                    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t_src + 1.0:.2f}",
                         "-i", str(source), "-frames:v", "1", "-vf", "scale=640:-2",
                         str(held_jpg)])
                    held_src = held_jpg
                    log("held frame taken from the source at the clip in-point")
                except Exception as e:
                    log(f"held frame from the source failed ({str(e)[:50]})")
            if str(held_src).endswith(".jpg"):
                freeze_png, why = held_src, "source frame at the clip in-point"
            else:
                freeze_png, why = best_held_frame(held_src, workdir)
            if freeze_png:
                log(f"frozen frame for the analysis: {why}")
            else:
                freeze_png = workdir / "freeze.png"
                try:
                    run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.15", "-i", str(seg),
                         "-frames:v", "1", str(freeze_png)])
                    log("held frame fell back to the last frame of the clip")
                except Exception as e:
                    freeze_png = None
                    log(f"could not take the frozen frame ({str(e)[:50]})")
    if pending_repair:
        donors = [pth for _j, pth in accepted if pth is not None]
        if not donors:
            # One sentence used to cover two different failures, and it recommended a flag
            # the caller had often already passed. Say which one it was, with the reason the
            # cuts were rejected, so the next person does not chase the wrong thing.
            why = "; ".join(REJECT_WHY[:3]) or "no reason was recorded"
            if FOOTAGE_MODE == "visual":
                raise RuntimeError(
                    f"no cut could be rendered from this video ({why}). Nothing was "
                    f"rendered and no file was written. The footage mode is visual, so a "
                    f"missing face is not the cause: ffmpeg could not produce a usable cut "
                    f"from the source at the timestamps the script asked for.")
            raise RuntimeError(
                f"no cut passed the face gate: the footage has no usable frontal face "
                f"({why}). Nothing was rendered and no file was written. Use footage where "
                f"a person faces the camera, or pass --footage visual for b-roll with no "
                f"presenter.")
        for seg in pending_repair:
            shutil.copyfile(donors[0], seg)
        log(f"{len(pending_repair)} cut(s) share the first passing cut")
    assemble(segments, narration, ass_path, Path(args.output))
    # the delivery sheet: what is in the file, measured from the file
    try:
        _d = ffprobe_duration(Path(args.output))
        _wh = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=width,height", "-of", "csv=p=0",
                              str(args.output)], capture_output=True, text=True).stdout.strip()
        _qa = {
            "output": str(Path(args.output).resolve()),
            "duration_s": round(_d, 1),
            "resolution": _wh.replace(",", "x"),
            "beats": [{"role": b.get("role", ""), "words": len(b["say"].split()),
                       "source_at_s": (round(starts[i], 1) if starts and i < len(starts) else None),
                       "text": b["say"]} for i, b in enumerate(beats)],
            "words_total": sum(len(b["say"].split()) for b in beats),
            "voice": args.voice,
            "voice_kind": ("cloned (voice-dir)" if getattr(args, "voice_dir", None)
                           else VOICE_KIND),
            "footage": ("source card, cropped, held after the clip" if CARD_MODE
                        else "source footage" if args.source_clips else "generated scenes"),
            "hook_sec": round(hook_sec, 1),
            "hook_first_clause_s": round(clause, 1),
            "rejected_moments": len(REJECTS),
            "warnings": ([f"{len(CAP_WARN)} caption lines shrunk to fit"] if CAP_WARN else []),
            "length_floor_30s": _d >= 30.0,
        }
        (workdir / "qa.json").write_text(json.dumps(_qa, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
        if not _qa["length_floor_30s"]:
            # a gate that reports and ships in silence is a gate nobody reads. The length
            # is set by the script's own words and is not padded, so this is not fatal -
            # but the file says so next to itself and the log says it in capitals.
            _note = (f"below the 30s length floor: this render is {_d:.1f}s because the "
                     f"script's own words came to that. Nothing was padded. Shorten the "
                     f"target or lengthen the script.")
            log(f"WARNING {_note}")
            try:
                Path(args.output).with_suffix(".below30s.txt").write_text(_note + "\n",
                                                                          encoding="utf-8")
            except Exception as e:
                log(f"could not write the length-floor note ({str(e)[:60]})")
        log(f"QA: {_qa['duration_s']}s, {_qa['resolution']}, {_qa['words_total']} words, "
            f"{_qa['footage']}, voice {_qa['voice_kind']}, floor30 {'pass' if _qa['length_floor_30s'] else 'FAIL'}")
    except Exception as e:
        log(f"QA report failed ({str(e)[:60]})")

    log(f"rejected moments this render: {len(REJECTS)}")
    dur = ffprobe_duration(args.output)
    size = Path(args.output).stat().st_size / 1e6
    print(json.dumps({"output": str(Path(args.output).resolve()),
                      "duration_s": round(dur, 2), "size_mb": round(size, 2),
                      "resolution": f"{W}x{H}", "title": short_title,
                      "below_length_floor": dur < 30.0,
                      "beats": [b["say"] for b in beats]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
