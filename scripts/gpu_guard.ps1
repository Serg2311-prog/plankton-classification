#Requires -Version 5.1
param(
    [string]$JobName = 'plankton-stage-b',
    [string]$StageLog = '',
    [int]$StopCelsius = 90,
    [int]$ImmediateCelsius = 93
)
$ErrorActionPreference = 'Stop'
. 'C:\AI-Server\scripts\job_state.ps1'
$Root = 'C:\AI-Server\projects\plankton-classification'
$log = Join-Path $Root 'artifacts\logs\gpu_guard.log'
$jobDir = "C:\AI-Server\logs\jobs\$JobName"
if (-not $StageLog) { $StageLog = Join-Path $Root 'artifacts\logs\stage_b.log' }
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$hot = 0

$utf8 = New-Object System.Text.UTF8Encoding $false
function Write-Guard([string]$Message) {
    [System.IO.File]::AppendAllText($log, ("{0} {1}{2}" -f (Get-Date).ToString('o'), $Message, [Environment]::NewLine), $utf8)
}

function Stop-Training([string]$Reason) {
    Write-Guard "STOP $Reason"
    & powershell -NoProfile -ExecutionPolicy Bypass -File 'C:\AI-Server\scripts\stop_job.ps1' -Name $JobName
    exit 2
}

Write-Guard "watching $JobName stop=${StopCelsius}C immediate=${ImmediateCelsius}C log=$StageLog"
while ($true) {
    if (-not (Test-Path (Join-Path $jobDir 'status.json'))) {
        Start-Sleep -Seconds 5
        continue
    }
    $record = Sync-JobRecord -JobDirectory $jobDir
    $status = $record.Status
    if ($status.state -ne 'running' -or -not $record.Alive) {
        Write-Guard "job state=$($status.state) alive=$($record.Alive)"
        exit 0
    }
    if (Test-Path $StageLog) {
        $tail = Get-Content $StageLog -Tail 40 -Encoding UTF8 -ErrorAction SilentlyContinue
        $text = $tail -join "`n"
        if ($text -match 'CUDA out of memory|CUDA error|device-side assert') {
            Stop-Training 'cuda error in stage log'
        }
    }
    $raw = & nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits
    $parts = $raw.Split(',') | ForEach-Object { $_.Trim() }
    $temp = [double]$parts[0]
    Write-Guard ("temp={0}C util={1}% vram={2}MiB power={3}W" -f $parts[0], $parts[1], $parts[2], $parts[3])
    if ($temp -ge $ImmediateCelsius) {
        Stop-Training "temperature $temp C"
    }
    if ($temp -ge $StopCelsius) { $hot += 1 } else { $hot = 0 }
    if ($hot -ge 2) {
        Stop-Training "temperature $temp C on two samples"
    }
    Start-Sleep -Seconds 20
}
