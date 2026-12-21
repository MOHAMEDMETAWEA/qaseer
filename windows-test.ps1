$ErrorActionPreference = "Stop"
Write-Output "== upload"
$form = @{ file = Get-Item "$PSScriptRoot\sample.mp4"; duration = "40" }
$r = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/upload" -Method Post -Form $form
$id = $r.job_id
Write-Output "job $id"
$done = $false
for ($i = 0; $i -lt 300; $i++) {
    Start-Sleep -Seconds 5
    $s = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/status/$id"
    Write-Output "$($s.status) $($s.percent)% $($s.error)"
    if ($s.status -eq "done") { $done = $true; break }
    if ($s.status -eq "error") { throw "pipeline error: $($s.error)" }
}
if (-not $done) { throw "the pipeline never finished" }
Write-Output "== download"
Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/download/$id" -OutFile "$PSScriptRoot\short.mp4" -UseBasicParsing
$len = (Get-Item "$PSScriptRoot\short.mp4").Length
Write-Output "short.mp4 = $len bytes"
if ($len -lt 200000) { throw "the short is only $len bytes - that is not a finished video" }

Write-Output "== probe"
$probe = & ffprobe -v error -select_streams v:0 -show_entries stream=width,height -show_entries format=duration -of default=nw=1 "$PSScriptRoot\short.mp4" 2>&1
Write-Output ($probe -join " | ")
$txt = $probe -join " "
if ($txt -notmatch "width=1080") { throw "the short is not 1080 wide" }
if ($txt -notmatch "height=1920") { throw "the short is not 1920 tall (not vertical)" }
$dur = 0.0
foreach ($line in $probe) { if ($line -match "^duration=([0-9.]+)") { $dur = [double]$matches[1] } }
Write-Output "duration = $dur"
if ($dur -lt 5) { throw "the short is only $dur seconds" }

Write-Output "== captions"
& ffmpeg -y -v error -ss 8 -i "$PSScriptRoot\short.mp4" -frames:v 1 "$PSScriptRoot\frame-check.png" 2>&1 | Out-Null
if (-not (Test-Path "$PSScriptRoot\frame-check.png")) { throw "could not take a frame to check captions" }
Write-Output "frame-check.png written - open it and confirm the Arabic caption is burned in"

Write-Output "SHORT OK: $len bytes, $dur s, 1080x1920"
