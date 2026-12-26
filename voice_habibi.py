#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
voice_habibi.py - the cloned-voice backend for qaseer (Habibi-TTS Specialized/IRQ).

This is an ADDITIONAL voice engine next to edge-tts. It does not replace anything:
yt2short.py picks it with --voice-engine habibi (or YT2SHORT_VOICE_ENGINE=habibi),
and falls back to edge-tts with a printed reason if this module cannot run.

Proven recipe (do not re-derive):
  habibi-tts 0.1.4 + f5-tts 1.2.0, torch 2.8.0 CPU, vocos vocoder,
  torchaudio.load patched to soundfile (torchcodec workaround),
  DiT built in bfloat16 because fp32 does not fit in a small machine's RAM.
Cost on one CPU core: about 30x realtime at nfe=32, about 17x at nfe=16.

Configuration (environment or config.bat):
  YT2SHORT_HABIBI_REF        reference clip (wav, 5-15 s of one speaker)
  YT2SHORT_HABIBI_REF_TEXT   the exact words spoken in that clip
  YT2SHORT_HABIBI_MODEL_DIR  where model_100000.safetensors + vocab.txt live
  YT2SHORT_HABIBI_CACHE      per-line wav cache (repeat renders are free)
  YT2SHORT_HABIBI_NFE        denoising steps, default 32
  YT2SHORT_HABIBI_DTYPE      bf16 (default) or fp32 for the CPU compute dtype
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CKPT_URL = ("https://huggingface.co/SWivid/Habibi-TTS/resolve/main/"
            "Specialized/IRQ/model_100000.safetensors")
VOCAB_URL = ("https://huggingface.co/SWivid/Habibi-TTS/resolve/main/Specialized/IRQ/vocab.txt")
CKPT_BYTES = 1348775729
CKPT_NAME = "model_100000.safetensors"
VOCAB_NAME = "vocab.txt"
SR = 24000

# measured on one CPU core: rtf ~= 1.05 * nfe
RTF_PER_STEP = 1.05
# What a free Colab T4 should do with fp16 at 32 steps. EXPECTED, not measured:
# there is no GPU on the machine this backend was written on.
GPU_RTF_EXPECTED = 3.0
CHARS_PER_SEC = 13.0

_ENGINE = None
_DEVICE = {"device": None, "name": None}


def pick_device(prefer=None):
    """cuda when a usable NVIDIA GPU is there, cpu otherwise. Never hard-coded.

    On a GPU the same 32 steps take seconds instead of minutes; on a laptop with no
    card nothing changes. The choice is logged and recorded so the UI and the QA
    report can say which one actually ran.
    """
    want = (prefer or os.environ.get("YT2SHORT_VOICE_DEVICE") or "auto").strip().lower()
    try:
        import torch
    except Exception:
        return "cpu", "cpu (torch missing)"
    try:
        if want in ("auto", "cuda") and torch.cuda.is_available():
            return "cuda", torch.cuda.get_device_name(0)
    except Exception as e:
        return "cpu", f"cpu (cuda check failed: {type(e).__name__})"
    if want == "cuda":
        return "cpu", "cpu (cuda requested but not available)"
    return "cpu", "cpu"


def device_info():
    """Which device this process uses, without importing torch when it is known."""
    if _DEVICE["device"]:
        return dict(_DEVICE)
    d, name = pick_device()
    return {"device": d, "name": name}


# ------------------------------------------------------------------ config --
def _ref_files():
    """The owner's own reference wins; the bundled generic Iraqi clip is the
    fallback so the engine can be tried before a personal recording exists."""
    env_ref = os.environ.get("YT2SHORT_HABIBI_REF")
    own = Path(env_ref) if env_ref else (HERE / "voice" / "ref.wav")
    if own.is_file():
        return own, (HERE / "voice" / "ref.txt"), False
    return (HERE / "voice" / "ref_example.wav"), (HERE / "voice" / "ref_example.txt"), True


def config():
    ref, ref_txt_default, is_example = _ref_files()
    ref_txt_env = os.environ.get("YT2SHORT_HABIBI_REF_TEXT")
    if ref_txt_env and Path(ref_txt_env).is_file():
        ref_text = Path(ref_txt_env).read_text(encoding="utf-8").strip()
    elif ref_txt_env:
        ref_text = ref_txt_env.strip()
    else:
        ref_text = (ref_txt_default.read_text(encoding="utf-8").strip()
                    if ref_txt_default.is_file() else "")
    cfg = {
        "ref": ref,
        "ref_text": ref_text,
        "model_dir": Path(os.environ.get("YT2SHORT_HABIBI_MODEL_DIR")
                          or (HERE / "models" / "habibi_irq")),
        "cache": Path(os.environ.get("YT2SHORT_HABIBI_CACHE") or (HERE / "voice_cache")),
        "nfe": int(os.environ.get("YT2SHORT_HABIBI_NFE") or 32),
        "is_example_ref": is_example,
    }
    cfg["problems"] = []
    if not cfg["ref"].is_file():
        cfg["problems"].append(f"no reference clip at {cfg['ref']} (set YT2SHORT_HABIBI_REF)")
    if not cfg["ref_text"]:
        cfg["problems"].append(f"no reference transcript (put the exact words in "
                               f"{HERE / 'voice' / 'ref.txt'} or set YT2SHORT_HABIBI_REF_TEXT)")
    if cfg.get("is_example_ref"):
        print("voice: WARNING - using the bundled generic Iraqi reference clip "
              "(voice/ref_example.wav), not a personal recording. Drop your own clip in "
              "voice/ref.wav + voice/ref.txt to clone that speaker.", flush=True)
    return cfg


def available():
    """(ok, reason) - can this backend run in this environment at all?"""
    try:
        import torch  # noqa: F401
        import soundfile  # noqa: F401
        import f5_tts  # noqa: F401
        import habibi_tts  # noqa: F401
    except Exception as e:
        return False, f"{type(e).__name__}: {e} (pip install -r requirements-voice.txt)"
    return True, ""


def measured_rtf(cache_dir=None, nfe=32):
    """How fast this machine actually is, learned from the last run.

    A guess of 30x is wrong on a weak laptop and wrong again on a fast one, and the
    owner should not be surprised by either. The first run measures itself and every
    estimate after it uses the real number.
    """
    d = Path(cache_dir) if cache_dir else config()["cache"]
    f = Path(d) / "rtf.json"
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("device") and data["device"] != device_info()["device"]:
            return None, data            # a GPU number must not price a CPU run
        per_step = float(data["rtf"]) / max(1, int(data["nfe"]))
        return per_step * nfe, data
    except Exception:
        return None, None


def estimate(texts, nfe=32, cache_dir=None):
    """Seconds of wall clock. On CPU it is measured after the first run; on a GPU it
    is an expectation, because no GPU exists where this was written."""
    chars = sum(len(t) for t in texts)
    speech = chars / CHARS_PER_SEC
    dev = device_info()["device"]
    if dev == "cuda":
        rtf = float(os.environ.get("YT2SHORT_HABIBI_GPU_RTF") or GPU_RTF_EXPECTED)
        return {"chars": chars, "speech_seconds": round(speech, 1),
                "wall_seconds": round(speech * rtf + 15, 0), "nfe": nfe,
                "rtf": round(rtf, 1), "rtf_source": "expected on gpu", "device": dev}
    measured, _ = measured_rtf(cache_dir, nfe)
    forced = os.environ.get("YT2SHORT_HABIBI_RTF")
    if forced:
        try:
            measured, source = float(forced), "set by YT2SHORT_HABIBI_RTF"
        except ValueError:
            source = None
    else:
        source = None
    rtf = measured or (RTF_PER_STEP * nfe)
    wall = speech * rtf + 20
    return {"chars": chars, "speech_seconds": round(speech, 1),
            "wall_seconds": round(wall, 0), "nfe": nfe, "rtf": round(rtf, 1),
            "rtf_source": source or ("measured" if measured else "estimate"),
            "device": dev}


# ------------------------------------------------------- model + checkpoint --
def ensure_model(cfg, log=print):
    d = cfg["model_dir"]
    d.mkdir(parents=True, exist_ok=True)
    ckpt, vocab = d / CKPT_NAME, d / VOCAB_NAME
    if not (ckpt.is_file() and ckpt.stat().st_size == CKPT_BYTES):
        log(f"voice: downloading the IRQ checkpoint, 1.35 GB, once -> {ckpt}")
        _download(CKPT_URL, ckpt)
        if ckpt.stat().st_size != CKPT_BYTES:
            raise RuntimeError(f"checkpoint size {ckpt.stat().st_size} != {CKPT_BYTES}")
    if not (vocab.is_file() and vocab.stat().st_size > 1000):
        _download(VOCAB_URL, vocab)
    return ckpt, vocab


def _download(url, dest):
    import urllib.request
    tmp = str(dest) + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("content-length") or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total and got % (128 << 20) < (1 << 20):
                print(f"voice:   {got / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
    os.replace(tmp, dest)


def resolve_dtype(dtype=None):
    """The DiT compute dtype on the CPU: "fp32" or "bf16".

    The argument wins, then YT2SHORT_HABIBI_DTYPE, then bf16 - the dtype the model was
    measured with. Anything unrecognised stays bf16 instead of raising: a typo in an
    environment variable must not stop the voice from loading.
    """
    want = str(dtype or os.environ.get("YT2SHORT_HABIBI_DTYPE") or "bf16").strip().lower()
    return {"fp32": "fp32", "float32": "fp32",
            "bf16": "bf16", "bfloat16": "bf16"}.get(want, "bf16")


def load_engine(cfg, log=print, dtype=None):
    """Build the DiT in bfloat16 and stream the checkpoint into it. Cached.

    `dtype` is "fp32" or "bf16" for the CPU path (see resolve_dtype). It used to be
    read from a name that was never defined here, so every CPU load died with
    NameError and the caller quietly fell back to edge-tts: the cloned voice could
    only ever run on a machine with a GPU.
    """
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    _th = os.environ.get("YT2SHORT_VOICE_THREADS")
    n_th = int(_th) if _th else max(1, (os.cpu_count() or 2) - 1)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n_th)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ckpt, vocab = ensure_model(cfg, log=log)

    import torch
    import torchaudio
    import soundfile as sf

    device, dev_name = pick_device()
    _DEVICE["device"], _DEVICE["name"] = device, dev_name
    torch.set_num_threads(n_th)
    torch.set_grad_enabled(False)
    log(f"voice: device {device} ({dev_name})")

    def _sf_load(path, **kw):
        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
        return torch.from_numpy(data.T.copy()), sr

    try:
        torchaudio.load(str(cfg["ref"]))
        log("voice: torchaudio native backend ok")
    except Exception as e:
        log(f"voice: torchcodec workaround ({type(e).__name__}) - loading audio with soundfile")
        torchaudio.load = _sf_load

    from safetensors import safe_open
    from omegaconf import OmegaConf
    from hydra.utils import get_class
    from importlib.resources import files
    from f5_tts.model import CFM
    from f5_tts.model.utils import get_tokenizer
    from f5_tts.infer.utils_infer import load_vocoder, preprocess_ref_audio_text
    from habibi_tts.infer.utils_infer import infer_process

    cfgm = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    arch = OmegaConf.to_container(cfgm.model.arch)
    mel = cfgm.model.mel_spec
    vmap, vsize = get_tokenizer(str(vocab), "custom")
    model_cls = get_class(f"f5_tts.model.{cfgm.model.backbone}")

    if device == "cuda":
        # T4 and older cards have no native bfloat16: fp16 is the right one there.
        cap = torch.cuda.get_device_capability(0)
        torch_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    else:
        # CPU: bf16 unless fp32 is asked for. resolve_dtype is the only reader of that
        # choice, so no bare name is left to raise here.
        torch_dtype = torch.float32 if resolve_dtype(dtype) == "fp32" else torch.bfloat16
    log(f"voice: dtype {torch_dtype} on {device}")
    if torch_dtype is torch.bfloat16:
        torch.set_default_dtype(torch_dtype)
    dit = model_cls(**arch, text_num_embeds=vsize, mel_dim=mel.n_mel_channels)
    torch.set_default_dtype(torch.float32)
    dit = dit.to(torch_dtype).eval()
    _orig = dit.forward

    def _fwd(*a, **kw):
        a = tuple(x.to(torch_dtype) if torch.is_tensor(x) and x.is_floating_point() else x
                  for x in a)
        kw = {k: (v.to(torch_dtype) if torch.is_tensor(v) and v.is_floating_point() else v)
              for k, v in kw.items()}
        out = _orig(*a, **kw)
        return out.float() if torch.is_tensor(out) else out

    dit.forward = _fwd
    model = CFM(
        transformer=dit,
        mel_spec_kwargs=dict(n_fft=mel.n_fft, hop_length=mel.hop_length,
                             win_length=mel.win_length, n_mel_channels=mel.n_mel_channels,
                             target_sample_rate=mel.target_sample_rate,
                             mel_spec_type=mel.mel_spec_type),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vmap,
    ).eval()

    params, bufs = dict(model.named_parameters()), dict(model.named_buffers())
    matched = 0
    with safe_open(str(ckpt), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        prefix = "ema_model." if any(k.startswith("ema_model.") for k in keys) else ""
        for k in keys:
            name = k[len(prefix):] if prefix and k.startswith(prefix) else k
            t = f.get_tensor(k)
            if name in params:
                if params[name].shape == t.shape:
                    params[name].data.copy_(t.to(params[name].dtype))
                    matched += 1
            elif name in bufs:
                bufs[name].copy_(t.to(bufs[name].dtype))
                matched += 1
            del t
    log(f"voice: checkpoint loaded ({matched} tensors, {torch_dtype})")
    if matched < 100:
        raise RuntimeError(f"only {matched} tensors matched the model - wrong checkpoint?")

    model = model.to(device)
    vocoder = load_vocoder(vocoder_name=mel.mel_spec_type, is_local=False, device=device)
    try:
        ref_audio, ref_text = preprocess_ref_audio_text(str(cfg["ref"]), cfg["ref_text"],
                                                        show_info=log, device=device)
    except TypeError:
        # f5-tts 1.2.x dropped the device argument: the reference clip is decoded on the
        # CPU either way and travels with the model. Passing it made the whole backend
        # die with "unexpected keyword argument 'device'" before a single line rendered.
        ref_audio, ref_text = preprocess_ref_audio_text(str(cfg["ref"]), cfg["ref_text"],
                                                        show_info=log)
    log("voice: engine ready")
    _ENGINE = {"model": model, "vocoder": vocoder, "infer_process": infer_process,
               "ref_audio": ref_audio, "ref_text": ref_text, "dtype": str(torch_dtype),
               "device": device}
    return _ENGINE


# ---------------------------------------------------------------- chunking --
_SENT_END = ".!?؟۔\n"
_CLAUSE = "،,؛;:"


def _clean(text):
    """edge-tts uses ".." as a pause hint; the F5 tokenizer would read it oddly."""
    return re.sub(r"\s+", " ", re.sub(r"\.{2,}", "، ", text or "")).strip()


def split_text(text, max_chars=150):
    """Split one beat into sentence-sized TTS chunks (the model handles short
    utterances far better than a whole paragraph)."""
    pieces, buf = [], ""
    for ch in text.strip():
        buf += ch
        if ch in _SENT_END:
            if buf.strip():
                pieces.append(buf.strip())
            buf = ""
    if buf.strip():
        pieces.append(buf.strip())
    out = []
    for p in pieces:
        while len(p) > max_chars:
            cut = -1
            for i in range(min(len(p) - 1, max_chars), 20, -1):
                if p[i] in _CLAUSE or p[i] == " ":
                    cut = i
                    break
            if cut < 20:
                cut = p.rfind(" ", 0, max_chars) or max_chars
            out.append(p[:cut].strip())
            p = p[cut:].lstrip(" ،,")
        if p:
            out.append(p)
    return out or [text.strip()]


def _key(text, cfg, ref_hash):
    """Cache key: reference clip + steps + the exact words. The reference is hashed
    once per run, not per line, so a clip that moves mid-run cannot half-invalidate
    the cache."""
    h = hashlib.sha256()
    h.update(ref_hash)
    h.update(b"|" + str(cfg["nfe"]).encode())
    h.update(b"|" + text.encode("utf-8"))
    return h.hexdigest()[:32]


def _speak(text, engine, nfe, out_wav):
    import numpy as np
    import soundfile as sf
    audio, fsr, _ = engine["infer_process"](
        engine["ref_audio"], engine["ref_text"], text, engine["model"], engine["vocoder"],
        show_info=lambda *a: None, progress=None, nfe_step=nfe,
        device=engine.get("device", "cpu"), dialect_id=None)
    audio = np.asarray(audio, dtype=np.float32)
    if fsr != SR:
        raise RuntimeError(f"unexpected sample rate {fsr}")
    sf.write(str(out_wav), audio, SR)
    return len(audio) / SR


# ------------------------------------------------------------------- entry --
def synthesize_beats(texts, workdir, log=print, cfg=None):
    """One wav per beat, cloned voice. Returns [Path, ...] in beat order.

    A GPU run that dies for any reason (driver, out of memory, a dtype the card does
    not like) is retried once on the CPU instead of failing the job. Lines already
    cached on the GPU stay cached: the audio is the audio.
    """
    try:
        return _synthesize_beats(texts, workdir, log=log, cfg=cfg)
    except Exception as e:
        if _DEVICE.get("device") == "cuda":
            log(f"voice: GPU run failed ({type(e).__name__}: {str(e)[:200]}) - "
                f"retrying the same lines on the CPU")
            release()
            os.environ["YT2SHORT_VOICE_DEVICE"] = "cpu"
            _DEVICE["device"] = None
            return _synthesize_beats(texts, workdir, log=log, cfg=cfg)
        raise


def _synthesize_beats(texts, workdir, log=print, cfg=None):
    """The actual work behind synthesize_beats.

    Long beats are synthesised in sentence chunks and stitched with a small gap,
    so a single bad chunk cannot ruin the whole line. Every chunk is cached by
    (reference, nfe, text): editing one line only re-synthesises that line.
    """
    import numpy as np
    import soundfile as sf

    cfg = cfg or config()
    if cfg["problems"]:
        raise RuntimeError("; ".join(cfg["problems"]))
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cache = cfg["cache"]
    cache.mkdir(parents=True, exist_ok=True)
    nfe = cfg["nfe"]

    try:
        ref_hash = hashlib.sha256(Path(cfg["ref"]).read_bytes()).digest()
    except OSError as e:
        raise RuntimeError(f"the reference clip disappeared: {cfg['ref']} ({e})") from e

    est = estimate(texts, nfe, cache)
    log(f"voice: habibi-irq, {est['chars']} chars ~ {est['speech_seconds']:.0f}s of speech, "
        f"about {est['wall_seconds'] / 60:.0f} min at {est['rtf']:.0f}x realtime "
        f"(nfe={nfe}, {est['rtf_source']})")

    engine = load_engine(cfg, log=log)
    prog = workdir / "voice_progress.json"
    total_chunks = sum(len(split_text(t)) for t in texts)
    done = 0
    gen_s = 0.0        # seconds spent generating
    gen_audio = 0.0    # seconds of audio actually generated (cache hits excluded)
    t_start = time.time()
    paths = []
    for bi, text in enumerate(texts):
        parts = []
        for chunk in split_text(_clean(text)):
            ck = cache / f"{_key(chunk, cfg, ref_hash)}.wav"
            if ck.is_file() and ck.stat().st_size > 2000:
                data, _ = sf.read(str(ck), dtype="float32")
                log(f"voice: beat {bi + 1}/{len(texts)} chunk {done + 1}/{total_chunks} "
                    f"cached ({len(data) / SR:.1f}s)")
            else:
                t0 = time.time()
                # say something before the long wait, not after it: a 2 s line takes
                # about a minute on one core and silence looks like a hang
                log(f"voice: beat {bi + 1}/{len(texts)} chunk {done + 1}/{total_chunks} "
                    f"generating {len(chunk)} chars (~{len(chunk) / CHARS_PER_SEC:.1f}s "
                    f"audio, ~{len(chunk) / CHARS_PER_SEC * RTF_PER_STEP * nfe / 60:.1f} min)")
                dur = _speak(chunk, engine, nfe, ck)
                gen_s += time.time() - t0
                gen_audio += dur
                log(f"voice: beat {bi + 1}/{len(texts)} chunk {done + 1}/{total_chunks} "
                    f"{dur:.1f}s audio in {time.time() - t0:.0f}s "
                    f"({(time.time() - t0) / max(dur, .01):.1f}x)")
                data, _ = sf.read(str(ck), dtype="float32")
            parts.append(data)
            parts.append(np.zeros(int(0.12 * SR), dtype=np.float32))
            done += 1
            el = time.time() - t_start
            eta = (el / done) * (total_chunks - done) if done else 0
            try:
                prog.write_text(json.dumps({"done": done, "total": total_chunks,
                                            "eta_seconds": round(eta, 0),
                                            "elapsed_seconds": round(el, 0)}), encoding="utf-8")
            except Exception:
                pass
        full = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        out = workdir / f"voice_{bi:02d}.wav"
        sf.write(str(out), full, SR)
        paths.append(out)
    speech_s = sum(_dur(p) for p in paths)
    wall_s = time.time() - t_start
    # The rate has to be measured on lines that were actually generated. Counting
    # cache hits as "fast" would write a number that prices the next run wrong.
    rtf = (gen_s / gen_audio) if gen_audio > 0.5 else None
    if rtf:
        try:
            (cache / "rtf.json").write_text(json.dumps(
                {"rtf": round(rtf, 2), "nfe": nfe, "speech_seconds": round(speech_s, 2),
                 "wall_seconds": round(wall_s, 1), "device": _DEVICE["device"],
                 "device_name": _DEVICE["name"]}), encoding="utf-8")
        except Exception:
            pass
    if rtf:
        log(f"voice: {len(paths)} beats, {speech_s:.1f}s of speech, in {wall_s / 60:.1f} min "
            f"wall ({gen_audio:.1f}s generated at {rtf:.0f}x realtime on "
            f"{_DEVICE['device']}; {speech_s - gen_audio:.1f}s came from the cache)")
    else:
        log(f"voice: {len(paths)} beats, {speech_s:.1f}s of speech, in {wall_s / 60:.1f} min "
            f"wall (everything came from the cache)")
    try:
        prog.write_text(json.dumps({"done": done, "total": total_chunks, "eta_seconds": 0,
                                    "elapsed_seconds": round(time.time() - t_start, 0)}),
                        encoding="utf-8")
    except Exception:
        pass
    return paths


def release():
    """Drop the model once the voice is rendered. The DiT holds ~1.5 GB, and the
    caption step loads its own ASR model in the same process: on a small machine
    keeping both alive is what turns a finished voice into an out-of-memory kill."""
    global _ENGINE
    _ENGINE = None
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def _dur(path):
    import soundfile as sf
    info = sf.info(str(path))
    return info.frames / float(info.samplerate)
