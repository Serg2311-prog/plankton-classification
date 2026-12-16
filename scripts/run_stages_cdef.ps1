#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$Root = 'C:\AI-Server\projects\plankton-classification'
Set-Location $Root
$env:PYTHONUNBUFFERED = '1'
Remove-Item Env:PLANKTON_OUT -ErrorAction SilentlyContinue
Remove-Item Env:PLANKTON_PERSIST -ErrorAction SilentlyContinue
$mutex = New-Object System.Threading.Mutex($false, 'Global\PlanktonClassificationTraining')
$ownsMutex = $false
try {
    $ownsMutex = $mutex.WaitOne(0)
} catch [System.Threading.AbandonedMutexException] {
    $ownsMutex = $true
}
if (-not $ownsMutex) {
    $mutex.Dispose()
    Write-Output 'Обучение уже выполняется'
    exit 3
}
try {
    $logDir = Join-Path $Root 'artifacts\logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir 'stages_cdef.log'
    $python = 'C:\AI-Server\environments\cv\Scripts\python.exe'
    $utf8 = New-Object System.Text.UTF8Encoding $false
    function Add-Log([string]$Line) {
        [System.IO.File]::AppendAllText($script:log, ($Line + [Environment]::NewLine), $script:utf8)
    }
    Add-Log ("---- start {0} ----" -f (Get-Date).ToString('o'))
    & $python -u (Join-Path $Root 'scripts\run_all.py') --stage continue --skip-eda 2>&1 | ForEach-Object {
        Add-Log ([string]$_)
    }
    $code = $LASTEXITCODE
    if ($null -eq $code) { $code = 0 }
    Add-Log ("---- exit {0} code {1} ----" -f (Get-Date).ToString('o'), $code)
    exit $code
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() | Out-Null }
    $mutex.Dispose()
}
