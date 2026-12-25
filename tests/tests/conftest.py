"""Shared setup for the regression tests.

Run with:  python -m pytest tests -q

Nothing here touches the network, a real Whisper model, the Habibi checkpoint or a real
YouTube download. torch, f5-tts, cv2 and faster-whisper are stubbed or skipped, so the
suite runs on a plain machine with numpy, Pillow and fastapi installed.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
