@echo off
chcp 65001 >nul
cd /d "%~dp0"
title قاصر - تسطيب صوت بلال المقلَّد
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "ROOT=%~dp0"
set "RT=%ROOT%runtime"
set "PY=%RT%\python.exe"
set "LOG=%ROOT%launcher.log"

echo.
echo  ============================================
echo    تسطيب صوت بلال المقلَّد (مرة واحدة)
echo  ============================================
echo.

if not exist "%PY%" (
  echo  [مشكلة] بايثون الداخلي مش موجود. شغّل start.bat مرة واحدة الأول، وبعدها شغّل الملف ده.
  pause
  exit /b 1
)

echo  [1/2] بننزّل باكدجات الصوت، حوالي 2 جيجا. مرة واحدة بس، خد وقتك.
echo [voice] installing requirements-voice.txt >> "%LOG%"
"%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -r requirements-voice.txt >> "%LOG%" 2>&1
if errorlevel 1 (
  echo  [مشكلة] التسطيب فشل. التفاصيل في launcher.log
  echo  الأداة لسه شغالة بالصوت العراقي الجاهز من edge-tts، مفيش حاجة اتكسرت.
  pause
  exit /b 1
)
echo  الباكدجات: تمام
echo.

echo  [2/2] بننزّل موديل الصوت (1.35 جيجا) ونجهّزه. مرة واحدة بس.
echo [voice] warming the model >> "%LOG%"
"%PY%" -c "import voice_habibi as vh; cfg = vh.config(); vh.ensure_model(cfg); vh.load_engine(cfg); print('VOICE READY')" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo  [مشكلة] تنزيل الموديل فشل. بص في launcher.log، وبعدها شغّل الملف ده تاني.
  pause
  exit /b 1
)

echo.
echo  تمام. صوت بلال جاهز.
echo  فاضل حاجة واحدة: حط تسجيل بلال في voice\ref.wav ونصه الحرفي في voice\ref.txt،
echo  وبعدها من الصفحة اختار "صوت بلال المقلَّد".
echo.
pause
