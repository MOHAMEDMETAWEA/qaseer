"""start.bat: the launcher has to put the runtime's Scripts directory on PATH.

pip installs yt-dlp's console script into runtime\\Scripts, and yt2short finds yt-dlp
with shutil.which(), which reads PATH. Without that entry the bundled yt-dlp was
invisible and ingest failed with "yt-dlp not installed".
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_start_bat_puts_the_runtime_scripts_dir_on_path():
    bat = (ROOT / "start.bat").read_text(encoding="utf-8", errors="replace")
    path_lines = [line for line in bat.splitlines()
                  if line.strip().lower().startswith("set path=")]
    assert path_lines, "start.bat never sets PATH"
    scripts = [line for line in path_lines if "%RT%\\Scripts" in line]
    assert scripts, f"no PATH line carries %RT%\\Scripts: {path_lines}"


def test_the_scripts_dir_is_on_path_before_the_app_starts():
    bat = (ROOT / "start.bat").read_text(encoding="utf-8", errors="replace")
    assert "%RT%\\Scripts" in bat
    assert bat.index("%RT%\\Scripts") < bat.lower().index("uvicorn")


def test_the_runtime_dir_itself_is_on_path_too():
    bat = (ROOT / "start.bat").read_text(encoding="utf-8", errors="replace")
    path_lines = [line for line in bat.splitlines()
                  if line.strip().lower().startswith("set path=")]
    assert any(line.strip().startswith("set PATH=%RT%;") for line in path_lines)
