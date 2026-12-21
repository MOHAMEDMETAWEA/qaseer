@echo off
chcp 65001 >nul
cd /d "%~dp0"
title قاصر - تشغيل الأداة
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "ROOT=%~dp0"
set "RT=%ROOT%runtime"
set "PY=%RT%\python.exe"
set "DL=%ROOT%_downloads"
if exist config.bat call config.bat

echo.
echo  ============================================
echo    قاصر - من فيديو طويل لشورت جاهز
echo  ============================================
echo.

REM ---------- 1. python (مضمّن، مفيش تسطيب) ----------
if not exist "%PY%" (
  echo  [1/4] أول تشغيل: بنجهّز بايثون جوه الفولدر، مفيش تسطيب ومفيش صلاحيات أدمن.
  echo        الحجم حوالي 11 ميجا.
  if not exist "%DL%" mkdir "%DL%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile '%DL%\py.zip' -UseBasicParsing}catch{exit 1}"
  if errorlevel 1 (
    echo  [مشكلة] تنزيل بايثون فشل. اتأكد من النت وشغل start.bat تاني.
    pause
    exit /b 1
  )
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{Expand-Archive -Path '%DL%\py.zip' -DestinationPath '%RT%' -Force}catch{exit 1}"
  if not exist "%PY%" (
    echo  [مشكلة] فك ضغط بايثون فشل.
    pause
    exit /b 1
  )
  REM اسمح للفولدر إنه يشوف المكتبات اللي هتتثبت، وشغّل site
  powershell -NoProfile -Command "$p=Get-ChildItem '%RT%' -Filter '*._pth' | Select-Object -First 1; if($p){ $t=Get-Content $p.FullName; if(-not ($t -match '^\.\.$')){ $t = @('..') + $t }; if(-not ($t -match '^import site')){ $t += 'Lib\site-packages'; $t += 'import site' }; $t = $t -replace '^#\s*import site','import site'; Set-Content -Path $p.FullName -Value $t -Encoding ASCII }"
  echo        بنجهّز pip...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%DL%\get-pip.py' -UseBasicParsing}catch{exit 1}"
  if errorlevel 1 (
    echo  [مشكلة] تنزيل pip فشل. اتأكد من النت وشغل start.bat تاني.
    pause
    exit /b 1
  )
  "%PY%" "%DL%\get-pip.py" --no-warn-script-location
  if errorlevel 1 (
    echo  [مشكلة] تجهيز pip فشل.
    pause
    exit /b 1
  )
)

REM ---------- 2. ffmpeg ----------
set FF=
where ffmpeg >nul 2>nul && set FF=ffmpeg
if not defined FF if exist "%ROOT%ffmpeg\bin\ffmpeg.exe" set FF=%ROOT%ffmpeg\bin\ffmpeg.exe
if not defined FF (
  echo  [2/4] بننزّل ffmpeg مرة واحدة، حوالي 80 ميجا.
  if not exist "%DL%" mkdir "%DL%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile '%DL%\ffmpeg.zip' -UseBasicParsing}catch{exit 1}"
  if errorlevel 1 (
    echo  [مشكلة] تنزيل ffmpeg فشل. اتأكد من النت، أو نزّله من https://www.gyan.dev/ffmpeg/builds/ وفك ضغطه في مجلد اسمه ffmpeg جنب start.bat.
    pause
    exit /b 1
  )
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{Expand-Archive -Path '%DL%\ffmpeg.zip' -DestinationPath '%DL%\ffx' -Force; $d=Get-ChildItem '%DL%\ffx' -Directory | Select-Object -First 1; Move-Item $d.FullName '%ROOT%ffmpeg' -Force}catch{exit 1}"
  if exist "%ROOT%ffmpeg\bin\ffmpeg.exe" (
    set FF=%ROOT%ffmpeg\bin\ffmpeg.exe
  ) else (
    echo  [مشكلة] فك ضغط ffmpeg فشل.
    pause
    exit /b 1
  )
)
set PATH=%ROOT%ffmpeg\bin;%PATH%
echo  ffmpeg: تمام

REM ---------- 3. المتطلبات ----------
if not exist "%RT%\Lib\site-packages\faster_whisper" (
  echo  [3/4] بننزّل متطلبات الأداة، حوالي 120 ميجا، مرة واحدة.
  "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -r requirements.txt
  if errorlevel 1 (
    echo  [مشكلة] تنزيل المتطلبات فشل. اتأكد من النت وشغل start.bat تاني.
    pause
    exit /b 1
  )
)
echo  المتطلبات: تمام

REM ---------- 4. تشغيل ----------
echo.
echo  [4/4] بنشغل الأداة... المتصفح هيفتح لوحده.
echo        سيب الشباك ده مفتوح وانت شغّال.
echo.
start "" /min cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8000"
"%PY%" -m uvicorn app:app --host 127.0.0.1 --port 8000
echo.
echo  الأداة وقفت.
pause
