# اختبار مسار الصوت المقلَّد (habibi) من الـAPI، من غير أي تدخل يدوي.
# شغّل start.bat الأول، وبعدها شغّل الملف ده في PowerShell تاني:
#   powershell -ExecutionPolicy Bypass -File windows-test-voice.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$src = Join-Path $root "fresh_short_v2.mp4"
if (-not (Test-Path $src)) { throw "مش لاقي fresh_short_v2.mp4 جنب السكربت" }

Write-Output "== رفع الفيديو وطلب صوت بلال (30 ثانية)"
$form = @{ file = Get-Item $src; duration = "30"; voice_engine = "habibi" }
$r = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/script-upload" -Method Post -Form $form
$id = $r.job_id
Write-Output "job $id"

# 1) السكربت
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 5
    $s = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/status/$id"
    Write-Output "script: $($s.status) $($s.percent)%"
    if ($s.status -eq "done") { break }
    if ($s.status -eq "error") { throw "script step failed: $($s.error)" }
}
if (-not $s.script) { throw "مفيش سكربت رجع من الأداة" }
$beats = @()
for ($i = 0; $i -lt $s.script.Count; $i++) {
    $b = $s.script[$i]
    $role = if ($i -eq 0) { "hook" } elseif ($i -eq 1) { "clip" }
            elseif ($i -eq $s.script.Count - 1) { "opinion" } else { "analysis" }
    $beats += @{ say = $b.say; role = $role; visual = $b.visual }
}

# 2) الرندر بصوت بلال — ده اللي بياخد الدقايق
Write-Output "== رندر بصوت بلال (متوقع دقايق، والصوت بيتولد على المعالج)"
$body = @{ job_id = $id; beats = $beats; voice_engine = "habibi" } | ConvertTo-Json -Depth 6
$r2 = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/render" -Method Post -Body $body -ContentType "application/json"
$id2 = $r2.job_id
$last = ""
for ($i = 0; $i -lt 1200; $i++) {
    Start-Sleep -Seconds 5
    $s = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/status/$id2"
    $line = "$($s.status) $($s.percent)% $($s.voice)"
    if ($s.voice_progress) {
        $line += " | صوت: $($s.voice_progress.done)/$($s.voice_progress.total)"
        if ($s.voice_progress.eta_seconds) { $line += " فاضل ~$([math]::Round($s.voice_progress.eta_seconds/60)) د" }
    }
    if ($line -ne $last) { Write-Output $line; $last = $line }
    if ($s.status -eq "done") { break }
    if ($s.status -eq "error") { throw "render failed: $($s.error)" }
}

Write-Output "== تنزيل"
Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/download/$id2" -OutFile (Join-Path $root "short-voice.mp4") -UseBasicParsing
$f = Get-Item (Join-Path $root "short-voice.mp4")
Write-Output "short-voice.mp4 = $($f.Length) bytes"
if ($f.Length -lt 200000) { throw "الفيديو صغير أوي" }

$probe = & ffprobe -v error -select_streams v:0 -show_entries stream=width,height -show_entries format=duration -of default=nw=1 (Join-Path $root "short-voice.mp4") 2>&1
Write-Output ($probe -join " | ")
& ffmpeg -y -v error -ss 4 -i (Join-Path $root "short-voice.mp4") -frames:v 1 (Join-Path $root "voice-frame.png") 2>&1 | Out-Null
Write-Output "اتعمل voice-frame.png — افتحه واتأكد إن الكابشن العربي محروق وسليم"
Write-Output "VOICE TEST OK"
