"""yt2short: the defects confirmed by reading the source.

Each test states the bug it pins down. Nothing here calls a real model, whisper, yt-dlp
or YouTube: llm_text is replaced with a fake and the HTTP cases use a local server.
"""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import yt2short

ROOT = Path(yt2short.__file__).resolve().parent

# A hook that passes every gate the code applies: 4 words, a 2-word first clause, and a
# number word (خمسة), and every content word appears in TRANSCRIPT below.
GOOD_HOOK = "خمسة ملايين.. فلوس ضايعة"
# 14 words, so it is rejected as a hook but is still a well-formed sentence.
BAD_HOOK = "خمسة ملايين دولار ضايعة في مشروع ما كان له أي معنى أصلاً من البداية"
TRANSCRIPT = ("المشروع خسر خمسة ملايين دولار والفلوس ضايعة في حاجة ما تستاهل، "
              "والناس اللي دفعت ما خدتش حاجة. " * 20)


def _script(hook, beats=4):
    out = [{"say": hook, "role": "hook", "visual": "a man at a desk"}]
    for _ in range(beats - 2):
        out.append({"say": " ".join(["كلمة"] * 20), "role": "analysis", "visual": "a chart"})
    out.append({"say": " ".join(["رأي"] * 20), "role": "opinion", "visual": "a man"})
    return json.dumps({"title": "عنوان", "beats": out}, ensure_ascii=False)


class FakeLLM:
    """Answers the three prompts the script step can send, and counts repairs."""

    def __init__(self, script, good_hook=GOOD_HOOK, fail_repairs=0):
        self.script = script
        self.good_hook = good_hook
        self.fail_repairs = fail_repairs
        self.repairs = 0

    def __call__(self, prompt):
        if prompt.startswith("اكتب هوك واحد قصير"):
            self.repairs += 1
            return BAD_HOOK if self.repairs <= self.fail_repairs else self.good_hook
        if prompt.startswith("من النص التالي"):
            return self.good_hook
        return self.script


# ---------------------------------------------------------- 2. extractive hook --
def test_extractive_hook_uses_the_hook_the_model_wrote(monkeypatch):
    """require_figure was neither a parameter nor a global, so the NameError was caught
    by the function's own except and every call fell to the mechanical fallback."""
    beats = [{"say": "حاجة قديمة", "role": "hook", "visual": "v"},
             {"say": "ب", "role": "clip", "visual": "v"}]
    monkeypatch.setattr(yt2short, "llm_text", lambda prompt: GOOD_HOOK)
    out = yt2short.extractive_hook(TRANSCRIPT, beats)
    assert out[0]["say"] == GOOD_HOOK


def test_extractive_hook_honours_require_figure(monkeypatch):
    # a figure as a word, not as a digit: it passes the hook rule but fails --hook-figure
    no_digit = "خمسة ملايين.. ضايعة"
    beats = [{"say": "حاجة قديمة", "role": "hook", "visual": "v"}]
    monkeypatch.setattr(yt2short, "llm_text", lambda prompt: no_digit)
    assert yt2short.extractive_hook(TRANSCRIPT, beats, require_figure=False)[0]["say"] == no_digit
    again = [{"say": "حاجة قديمة", "role": "hook", "visual": "v"}]
    out = yt2short.extractive_hook(TRANSCRIPT, again, require_figure=True)
    assert out[0]["say"] != no_digit


# ---------------------------------------------------------------- 3. fix_hook --
def test_fix_hook_does_not_edit_the_list_it_was_given(monkeypatch):
    """fix_hook mutated beats[0]["say"] in place, so the caller's `fixed[0]["say"] !=
    beats[0]["say"]` compared a value with itself and was always false."""
    beats = [{"say": BAD_HOOK, "role": "hook", "visual": "v"},
             {"say": "ب", "role": "analysis", "visual": "v"}]
    before = json.dumps(beats, ensure_ascii=False)
    monkeypatch.setattr(yt2short, "llm_text", lambda prompt: GOOD_HOOK)
    fixed = yt2short.fix_hook(beats, "عنوان", transcript=TRANSCRIPT)
    assert json.dumps(beats, ensure_ascii=False) == before
    assert fixed[0]["say"] == GOOD_HOOK


def test_write_script_returns_the_repaired_hook(monkeypatch):
    monkeypatch.setattr(yt2short, "llm_text", FakeLLM(_script(BAD_HOOK)))
    title, beats = yt2short.write_script(TRANSCRIPT, "عنوان", 40, 4)
    assert beats[0]["say"] == GOOD_HOOK


def test_write_script_returns_the_repair_from_the_last_resort(monkeypatch):
    """The second call site compared the value with itself and then returned `best`,
    which still held the rejected hook; a successful repair died as
    RuntimeError("could not get a usable script")."""
    monkeypatch.setattr(yt2short, "llm_text", FakeLLM(_script(BAD_HOOK), fail_repairs=6))
    title, beats = yt2short.write_script(TRANSCRIPT, "عنوان", 40, 4)
    assert beats[0]["say"] == GOOD_HOOK


# -------------------------------------------------------------- 5. static_band --
def _frames(tmp_path, n=4):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(7)
    paths = []
    for i in range(n):
        arr = np.zeros((200, 100), dtype=np.uint8)
        arr[:100, :] = rng.integers(0, 255, size=(100, 100), dtype=np.uint8)  # moves
        band = np.zeros((40, 100), dtype=np.uint8)
        band[::2, :] = 255      # burned-in text lines: static and edge-heavy
        arr[120:160, :] = band
        path = tmp_path / f"f{i}.png"
        Image.fromarray(arr).save(path)
        paths.append(path)
    return paths


def test_static_band_finds_the_burned_in_text(tmp_path):
    """`if not rows_acc` tested a numpy array as a boolean inside a bare except, so the
    function raised on every call, swallowed it, and returned None: it never did work."""
    band = yt2short.static_band(_frames(tmp_path))
    assert band is not None
    y0, y1 = band
    assert 0.55 <= y0 < y1 <= 0.9


# ------------------------------------------------------------- 6. _download_to --
def test_download_to_does_not_append_the_body_twice(tmp_path):
    """A server that answers a Range request with 200 and no Content-Range sent the whole
    body every time and the loop appended it again on each pass."""
    body = bytes(range(256)) * 800          # 204 800 bytes
    hits = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits["n"] += 1
            payload = body if hits["n"] <= 3 else b""
            self.send_response(200)         # ignores Range, no Content-Range
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    dest = tmp_path / "media.bin"
    try:
        yt2short._download_to(f"http://127.0.0.1:{server.server_port}/v", dest,
                              chunk=65536, timeout=10)
    finally:
        server.shutdown()
        server.server_close()
    assert dest.stat().st_size == len(body)
    assert hits["n"] == 1


# ------------------------------------------------------------ 9. condense gate --
def test_script_sources_keeps_the_full_transcript_when_a_key_is_present(monkeypatch, tmp_path):
    """condense() ran above 1,400 characters whether or not an API key existed, and the
    fact check then checked against the lossy summary."""
    long = "جملة طويلة من الفيديو. " * 200
    assert len(long) > yt2short.DIGEST_BUDGET + 400

    def boom(*args, **kwargs):
        raise AssertionError("condense must not run when an API key is present")

    monkeypatch.setattr(yt2short, "condense", boom)
    writer, checker = yt2short.script_sources(long, tmp_path, has_key=True)
    assert writer == long
    assert checker == long


def test_script_sources_digests_only_for_the_keyless_endpoint(monkeypatch, tmp_path):
    long = "جملة طويلة من الفيديو. " * 200
    monkeypatch.setattr(yt2short, "condense", lambda transcript, workdir: "ملخص")
    writer, checker = yt2short.script_sources(long, tmp_path, has_key=False)
    assert writer == "ملخص"
    assert checker == long          # the fact check reads the transcript, not the digest


def test_script_sources_leaves_a_short_transcript_alone(monkeypatch, tmp_path):
    short = "نص قصير."
    monkeypatch.setattr(yt2short, "condense", lambda *a, **k: "ملخص")
    assert yt2short.script_sources(short, tmp_path, has_key=False) == (short, short)


def test_the_fact_check_is_handed_the_transcript():
    """Wiring check: the fact check must be called with the transcript side of
    script_sources(), never with the digest that went to the writer."""
    source = (ROOT / "yt2short.py").read_text(encoding="utf-8")
    assert "script_source, check_source = script_sources(" in source
    assert "fact_check(beats, check_source" in source


# ---------------------------------------------------------- 16. no stacked captions --
def test_captions_never_overlap():
    """Each caption group carried a flat 0.10s tail, which could exceed the next group's
    start inside the same beat: two caption boxes were drawn on the same frames of a real
    27s render."""
    beats = [{"say": " ".join(f"كلمة{i}" for i in range(12)), "role": "hook", "visual": "v"}]
    bounds = [{"t": i * 0.30, "d": 0.30,
               "w": f"كلمة{i}" + ("." if i == 5 else "")} for i in range(12)]
    events = yt2short.build_captions(beats, [(None, 3.0, bounds)], 0.0)
    assert len(events) >= 2, "a sentence break should split this into two caption lines"
    for first, second in zip(events, events[1:]):
        assert second[0] >= first[1] - 1e-9, f"caption {first[:2]} overlaps {second[:2]}"
    for start, end, *_ in events:
        assert end > start


# ---------------------------------------------------------- 15. caption tail --
def test_the_last_caption_never_outlives_the_render():
    """The trailing hold added a flat 8 seconds to the last caption event, with no clamp:
    on a 27s render the last line ended at 34.17s, 7.2s past the end of the video."""
    beats = [{"say": "خمسة ملايين دولار", "role": "hook", "visual": "v"}]
    bounds = [{"t": 0.0, "d": 0.4, "w": "خمسة"},
              {"t": 0.4, "d": 0.4, "w": "ملايين"},
              {"t": 0.8, "d": 0.4, "w": "دولار"}]
    voices = [(None, 1.2, bounds)]
    events = yt2short.build_captions(beats, voices, 0.0)
    assert events, "no caption events were built"
    assert events[-1][1] <= 1.2 + yt2short.GAP + 1e-6
    assert events[-1][1] > 1.0        # the hold still keeps the last line up a moment


# ---------------------------------------------------------- 14. provider replies --
def test_llm_text_unwraps_an_openai_envelope(monkeypatch):
    """The keyless endpoint answers with an OpenAI-style envelope now. Returning it raw
    put a JSON blob where the script should be, and the hook gate accepted it."""
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    envelope = json.dumps({
        "id": "pllns_abc", "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant",
                                              "content": "ثلاث اشتراكات.. توقف شهر"},
                     "finish_reason": "stop"}],
        "usage": {"total_tokens": 12},
    }).encode("utf-8")
    monkeypatch.setattr(yt2short, "http_post", lambda *a, **k: envelope)
    assert yt2short.llm_text("اكتب هوك") == "ثلاث اشتراكات.. توقف شهر"


def test_llm_text_returns_plain_text_unchanged(monkeypatch):
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(yt2short, "http_post", lambda *a, **k: b"just some words")
    assert yt2short.llm_text("اكتب هوك") == "just some words"


def test_hook_ok_rejects_a_raw_json_reply():
    """A compact JSON envelope has almost no spaces, so it used to fit the word cap and
    was accepted as the hook: the run then spoke it aloud."""
    blob = json.dumps({"id": "pllns_abc", "object": "chat.completion",
                       "choices": [{"message": {"content": "a b c"}}]})
    assert yt2short.hook_ok(blob) is False


# ---------------------------------------------------------- 13. edge-tts bounds --
def test_tts_edge_asks_for_word_boundaries(monkeypatch, tmp_path):
    """edge-tts defaults to boundary="SentenceBoundary" (since 7.2.0), so the service
    sends no WordBoundary metadata, tts_edge collects no bounds, and the captions fall
    back to proportional timing - the caption drift the word timings exist to avoid.

    The stub behaves like the real client: it only emits WordBoundary metadata when it
    was asked for word boundaries, so the old call returns an empty list.
    """
    import types

    seen = {}

    class FakeCommunicate:
        def __init__(self, text, voice="", *, rate="+0%", boundary="SentenceBoundary",
                     **kwargs):
            self.text = text
            self.boundary = boundary
            seen["boundary"] = boundary

        async def stream(self):
            for i, word in enumerate(self.text.split()):
                yield {"type": "audio", "data": b"\xff\xfb\x90\x00" * 64}
                yield {"type": ("WordBoundary" if self.boundary == "WordBoundary"
                                else "SentenceBoundary"),
                       "offset": i * 5_000_000, "duration": 4_000_000, "text": word}

    fake = types.ModuleType("edge_tts")
    fake.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", fake)

    line = "خمسة ملايين دولار ضايعة في مشروع"
    out = tmp_path / "line.mp3"
    bounds = yt2short.tts_edge(line, out, "ar-IQ-BasselNeural")
    assert seen["boundary"] == "WordBoundary"
    assert bounds, "no word bounds: the captions would drift on proportional timing"
    assert len(bounds) == len(line.split())
    assert all({"t", "d", "w"} <= set(b) for b in bounds)
    assert out.stat().st_size > 0


# ------------------------------------------------------- 10. temp cache names --
def test_path_stamp_is_the_same_in_another_process():
    """hash() is salted per process, so the cache names changed on every run and the
    cache never hit."""
    code = ("import sys; sys.path.insert(0, %r); import yt2short; "
            "print(yt2short._path_stamp('/a/b.mp4'))" % str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(ROOT), timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == yt2short._path_stamp("/a/b.mp4")


def test_no_builtin_hash_in_temp_cache_names():
    source = (ROOT / "yt2short.py").read_text(encoding="utf-8")
    assert "abs(hash(" not in source
    assert source.count("_path_stamp(") >= 4       # the definition plus three call sites


# -------------------------------------------------------------- 11. yunet order --
def test_yunet_prefers_the_bundled_model():
    bundled = str(ROOT / "yunet.onnx")
    assert bundled in yt2short.YUNET_PATHS
    assert yt2short.YUNET_PATHS.index(bundled) < yt2short.YUNET_PATHS.index("/tmp/y2.onnx")


def test_yunet_uses_the_first_path_that_exists(monkeypatch, tmp_path):
    import types

    first = tmp_path / "bundled.onnx"
    second = tmp_path / "fallback.onnx"
    first.write_bytes(b"x")
    second.write_bytes(b"y")
    used = {}

    class Detector:
        @staticmethod
        def create(path, *args, **kwargs):
            used["path"] = path
            return object()

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.FaceDetectorYN = Detector
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(yt2short, "YUNET_PATHS", [str(first), str(second)])
    monkeypatch.setattr(yt2short, "_YUNET", None)
    monkeypatch.setattr(yt2short, "_YUNET_TRIED", False)
    assert yt2short._yunet() is not None
    assert used["path"] == str(first)


def test_place_cuts_spreads_over_every_verified_stretch():
    """Clamping every cut into the longest stretch put one shot on screen four times."""
    import yt2short as y

    runs = [(5.0, 15.0, 6), (20.0, 30.0, 6), (35.0, 45.0, 6)]
    starts, moved, fits = y.place_cuts([6.0, 7.0, 8.0], runs)
    assert fits == 3
    assert len(starts) == 3
    assert len({s for s in starts}) == 3, starts
    assert starts[1] >= 20.0 and starts[2] >= 35.0, starts
    for s in starts:
        assert any(a <= s and s + 6.5 <= b for a, b, _n in runs), s


def test_place_cuts_keeps_a_minimum_gap_between_cuts():
    """The beat offsets follow the narration, so the early cuts piled up at the head."""
    import yt2short as y

    starts, _moved, _fits = y.place_cuts([7.5, 12.0, 16.5], [(5.0, 45.0, 20)])
    gaps = [round(b - a, 2) for a, b in zip(starts, starts[1:])]
    assert all(g >= 5.0 for g in gaps), gaps
    assert starts[-1] + 6.5 <= 45.0


def test_verbatim_captions_hold_each_line_for_its_own_wav(monkeypatch):
    """One caption per wav, the script's own words, and it never outlives its wav."""
    import yt2short as y

    monkeypatch.setattr(y, "CAPTIONS_VERBATIM", True)
    beats = [{"say": "سطر أول", "role": "hook"},
             {"say": "سطر ثانٍ طويل نوعاً ما", "role": "analysis"},
             {"say": "سطر ثالث", "role": "opinion"}]
    voices = [(None, 2.0, []), (None, 3.5, []), (None, 1.5, [])]
    events = y.build_captions(beats, voices, 0.0)
    assert [e[2] for e in events] == [b["say"] for b in beats]
    for (s, e, _t), (_p, dur, _b) in zip(events, voices):
        assert round(e - s, 2) <= round(dur, 2), (s, e, dur)
    assert round(events[1][0], 2) == round(2.0 + y.GAP, 2)


def test_broll_source_skips_the_speech_gate():
    """A b-roll upload carries no speech: the 40-word gate is for talking heads."""
    import pytest
    import yt2short as y

    with pytest.raises(RuntimeError):
        y.check_speech("", False)
    with pytest.raises(RuntimeError):
        y.check_speech("two words", False)
    assert y.check_speech("", True) is True
    assert y.check_speech("x " * 60, False) is True


def test_broll_without_a_script_says_so():
    """No speech and no supplied lines: there is nothing to say, and that is not silent."""
    import pytest
    import yt2short as y

    with pytest.raises(SystemExit):
        y.check_broll_script(True, False)
    assert y.check_broll_script(True, True) is True
    assert y.check_broll_script(False, False) is True
