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
set "LOG=%ROOT%launcher.log"

echo ===== qaseer launcher %date% %time% ===== > "%LOG%"
echo ROOT=%ROOT% >> "%LOG%"
if exist config.bat (
  call config.bat
  echo [config] loaded config.bat >> "%LOG%"
) else (
  echo [config] no config.bat (using defaults) >> "%LOG%"
)

echo.
echo  ============================================
echo    قاصر - من فيديو طويل لشورت جاهز
echo  ============================================
echo.

REM ---------- 1. python (مضمّن، مفيش تسطيب) ----------
if not exist "%PY%" (
  echo  [1/4] أول تشغيل: بنجهّز بايثون جوه الفولدر، مفيش تسطيب ومفيش صلاحيات أدمن.
  echo        الحجم حوالي 11 ميجا.
  echo [1/4] downloading embedded python >> "%LOG%"
  if not exist "%DL%" mkdir "%DL%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip' -OutFile '%DL%\py.zip' -UseBasicParsing}catch{Write-Error $_; exit 1}" >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] python download failed >> "%LOG%"
    echo  [مشكلة] تنزيل بايثون فشل. اتأكد من النت وشغل start.bat تاني.
    echo          التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{Expand-Archive -Path '%DL%\py.zip' -DestinationPath '%RT%' -Force}catch{Write-Error $_; exit 1}" >> "%LOG%" 2>&1
  if not exist "%PY%" (
    echo [ERROR] python extract failed >> "%LOG%"
    echo  [مشكلة] فك ضغط بايثون فشل. التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
  REM اسمح للفولدر إنه يشوف المكتبات اللي هتتثبت، وشغّل site
  powershell -NoProfile -Command "$p=Get-ChildItem '%RT%' -Filter '*._pth' | Select-Object -First 1; if($p){ $t=Get-Content $p.FullName; if(-not ($t -match '^\.\.$')){ $t = @('..') + $t }; if(-not ($t -match '^import site')){ $t += 'Lib\site-packages'; $t += 'import site' }; $t = $t -replace '^#\s*import site','import site'; Set-Content -Path $p.FullName -Value $t -Encoding ASCII }" >> "%LOG%" 2>&1
  echo        بنجهّز pip...
  echo [1/4] downloading get-pip.py >> "%LOG%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%DL%\get-pip.py' -UseBasicParsing}catch{Write-Error $_; exit 1}" >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] get-pip download failed >> "%LOG%"
    echo  [مشكلة] تنزيل pip فشل. اتأكد من النت وشغل start.bat تاني.
    echo          التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
  "%PY%" "%DL%\get-pip.py" --no-warn-script-location >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] get-pip execution failed >> "%LOG%"
    echo  [مشكلة] تجهيز pip فشل. التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
)
echo [1/4] python OK >> "%LOG%"

REM ---------- 2. ffmpeg ----------
set FF=
where ffmpeg >nul 2>nul && set FF=ffmpeg
if not defined FF if exist "%ROOT%ffmpeg\bin\ffmpeg.exe" set FF=%ROOT%ffmpeg\bin\ffmpeg.exe
if not defined FF (
  echo  [2/4] بننزّل ffmpeg مرة واحدة، حوالي 80 ميجا.
  echo [2/4] downloading ffmpeg >> "%LOG%"
  if not exist "%DL%" mkdir "%DL%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip' -OutFile '%DL%\ffmpeg.zip' -UseBasicParsing}catch{Write-Error $_; exit 1}" >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] ffmpeg download failed >> "%LOG%"
    echo  [مشكلة] تنزيل ffmpeg فشل. اتأكد من النت، أو نزّله من https://www.gyan.dev/ffmpeg/builds/ وفك ضغطه في مجلد اسمه ffmpeg جنب start.bat.
    echo          التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
  powershell -NoProfile -ExecutionPolicy Bypass -Command "try{Expand-Archive -Path '%DL%\ffmpeg.zip' -DestinationPath '%DL%\ffx' -Force; $d=Get-ChildItem '%DL%\ffx' -Directory | Select-Object -First 1; Move-Item $d.FullName '%ROOT%ffmpeg' -Force}catch{Write-Error $_; exit 1}" >> "%LOG%" 2>&1
  if exist "%ROOT%ffmpeg\bin\ffmpeg.exe" (
    set FF=%ROOT%ffmpeg\bin\ffmpeg.exe
  ) else (
    echo [ERROR] ffmpeg extract failed >> "%LOG%"
    echo  [مشكلة] فك ضغط ffmpeg فشل. التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
)
set PATH=%RT%;%RT%\Scripts;%ROOT%ffmpeg\bin;%PATH%
REM runtime\Scripts is where pip puts the console scripts: yt-dlp.exe lives there, and
REM yt2short finds it with shutil.which, i.e. through PATH. Without this line the
REM bundled yt-dlp is invisible to the pipeline and ingest fails with "yt-dlp not installed".
echo [2/4] ffmpeg OK (%FF%) >> "%LOG%"
echo  ffmpeg: تمام

REM ---------- 3. المتطلبات ----------
if not exist "%RT%\Lib\site-packages\faster_whisper" (
  echo  [3/4] بننزّل متطلبات الأداة، حوالي 120 ميجا، مرة واحدة.
  echo [3/4] installing requirements >> "%LOG%"
  "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -r requirements.txt >> "%LOG%" 2>&1
  if errorlevel 1 (
    echo [ERROR] pip install failed >> "%LOG%"
    echo  [مشكلة] تنزيل المتطلبات فشل. اتأكد من النت وشغل start.bat تاني.
    echo          التفاصيل محفوظة في launcher.log
    pause
    exit /b 1
  )
)
echo [3/4] requirements OK >> "%LOG%"
echo  المتطلبات: تمام

REM ---------- 3b. الصوت المقلَّد (بس لو مختار) ----------
if /i "%YT2SHORT_VOICE_ENGINE%"=="habibi" (
  "%PY%" -c "import habibi_tts" >nul 2>nul
  if errorlevel 1 (
    echo  [3b] بننزّل باكدجات صوت بلال، حوالي 2 جيجا، مرة واحدة.
    echo [3b] installing requirements-voice.txt >> "%LOG%"
    "%PY%" -m pip install --no-warn-script-location --disable-pip-version-check -r requirements-voice.txt >> "%LOG%" 2>&1
    if errorlevel 1 (
      echo  [تنبيه] تسطيب صوت بلال فشل. الأداة هتشتغل بالصوت العراقي الجاهز.
      echo [ERROR] voice requirements failed >> "%LOG%"
    )
  )
)

REM ---------- 4. تشغيل ----------
echo.
echo  [4/4] بنشغل الأداة... المتصفح هيفتح لوحده.
echo        سيب الشباك ده مفتوح وانت شغّال.
echo        لو حصل أي خطأ هتلاقيه في ملف launcher.log
echo.
echo [4/4] starting uvicorn on http://127.0.0.1:8000 >> "%LOG%"
start "" /min cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8000"
"%PY%" -m uvicorn app:app --host 127.0.0.1 --port 8000
set "RC=%ERRORLEVEL%"
echo [4/4] uvicorn exited with code %RC% >> "%LOG%"
echo.
echo  الأداة وقفت (كود الخروج: %RC%).
pause
