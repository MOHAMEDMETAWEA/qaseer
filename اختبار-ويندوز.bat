@echo off
chcp 65001 >nul
cd /d "%~dp0"
title اختبار ويندوز - قاصر
set PYTHONUTF8=1
set "LOG=%~dp0test-log.txt"
echo ===== اختبار ويندوز ===== > "%LOG%"
echo الوقت: %date% %time% >> "%LOG%"
ver >> "%LOG%" 2>&1
echo. >> "%LOG%"

echo [1/4] تشغيل الأداة باللانشر...
echo [1/4] start.bat >> "%LOG%"
start "" /min cmd /c "start.bat > launcher.log 2>&1"

set TRIES=0
:wait
timeout /t 5 >nul
powershell -NoProfile -Command "try{ $r=Invoke-WebRequest -Uri 'http://127.0.0.1:8000/healthz' -UseBasicParsing -TimeoutSec 4; if($r.StatusCode -eq 200){exit 0} else {exit 1} }catch{exit 1}" >nul 2>&1
if not errorlevel 1 goto ready
set /a TRIES+=1
if %TRIES% lss 120 goto wait
echo [فشل] الأداة ما قامتش على 127.0.0.1:8000 بعد 10 دقايق. >> "%LOG%"
echo ---- launcher.log ---- >> "%LOG%"
if exist launcher.log type launcher.log >> "%LOG%"
echo.
echo خلص الاختبار بالفشل. ابعت ملف test-log.txt.
pause
exit /b 1

:ready
set PATH=%~dp0ffmpeg\bin;%PATH%
echo [1/4] الأداة قامت. >> "%LOG%"

echo [2/4] عمل فيديو تجربة...
echo [2/4] sample >> "%LOG%"
if not exist sample.txt (
  echo [فشل] sample.txt مش موجود >> "%LOG%"
  echo خلص الاختبار بالفشل. ابعت ملف test-log.txt.
  pause
  exit /b 1
)
runtime\python.exe -m edge_tts --voice ar-IQ-BasselNeural -f sample.txt --write-media sample.mp3 >> "%LOG%" 2>&1
if not exist sample.mp3 (
  echo [فشل] الصوت ما اتولدش - يمكن النت >> "%LOG%"
  echo خلص الاختبار بالفشل. ابعت ملف test-log.txt.
  pause
  exit /b 1
)
ffmpeg -y -v error -f lavfi -i "color=c=0x223344:s=1280x720:r=25" -i sample.mp3 -c:v libx264 -preset ultrafast -pix_fmt yuv420p -c:a aac -shortest sample.mp4 >> "%LOG%" 2>&1
if not exist sample.mp4 (
  echo [فشل] ffmpeg ما عملش الفيديو >> "%LOG%"
  echo خلص الاختبار بالفشل. ابعت ملف test-log.txt.
  pause
  exit /b 1
)

echo [3/4] تشغيل الأداة على الفيديو... ده بياخد وقت، سيبه لوحده.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows-test.ps1" >> "%LOG%" 2>&1
if errorlevel 1 (
  echo.
  echo خلص الاختبار بالفشل. ابعت ملف test-log.txt اللي جنب الملف ده.
  pause
  exit /b 1
)

echo [4/4] تم.
echo [4/4] نجح >> "%LOG%"
echo.
echo الاختبار نجح: الشورت اتعمل. ابعت ملف test-log.txt ومعاه short.mp4 لو حبيت.
pause
