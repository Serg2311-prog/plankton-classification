#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$Root = 'C:\AI-Server\projects\plankton-classification'
Set-Location $Root
$env:PYTHONUNBUFFERED = '1'
Remove-Item Env:PLANKTON_OUT -ErrorAction SilentlyContinue
Remove-Item Env:PLANKTON_PERSIST -ErrorAction SilentlyContinue
$logDir = Join-Path $Root 'artifacts\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'stage_b.log'
$python = 'C:\AI-Server\environments\cv\Scripts\python.exe'
Add-Content -Path $log -Value ("---- start {0} ----" -f (Get-Date).ToString('o')) -Encoding UTF8
& $python -u (Join-Path $Root 'scripts\run_all.py') --stage B --skip-eda *>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
Add-Content -Path $log -Value ("---- exit {0} code {1} ----" -f (Get-Date).ToString('o'), $code) -Encoding UTF8
exit $code
