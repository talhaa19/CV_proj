# Launches scripts/run_adamm_main_training.py as a genuinely detached
# process -- directive section 11/19: "must continue independently of the
# Claude Code session or its usage limit." Start-Process creates a process
# not tied to this launching shell's console, with full stdout/stderr
# redirection to a persistent log file.
#
# Usage: powershell -File scripts\launch_adamm_training.ps1 -TotalHours 4.0 -PatchSize 64

param(
    [double]$TotalHours = 4.0,
    [int]$PatchSize = 64,
    [int]$BaseChannels = 16,
    [int]$NThreads = 4,
    [int]$TeacherFraction = 35  # percent, avoids PowerShell double-parsing quirks; divided by 100 below
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Script = Join-Path $ProjectRoot "scripts\run_adamm_main_training.py"
$LogDir = Join-Path $ProjectRoot "artifacts\adamm_cpu"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$StdoutLog = Join-Path $LogDir "launcher_stdout.log"
$StderrLog = Join-Path $LogDir "launcher_stderr.log"
$TeacherFrac = $TeacherFraction / 100.0

$ArgList = @(
    $Script,
    "--total-hours", $TotalHours,
    "--patch-size", $PatchSize,
    "--base-channels", $BaseChannels,
    "--n-threads", $NThreads,
    "--teacher-fraction", $TeacherFrac
)

$proc = Start-Process -FilePath $Python -ArgumentList $ArgList -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $StdoutLog -RedirectStandardError $StderrLog `
    -WindowStyle Hidden -PassThru

Write-Output "Launched AdaMM training as a detached process."
Write-Output "PID: $($proc.Id)"
Write-Output "Log (structured, this script's own log() calls): $LogDir\training.log"
Write-Output "Stdout (raw): $StdoutLog"
Write-Output "Stderr (raw): $StderrLog"
Write-Output "Live progress JSONL: $LogDir\training_progress.jsonl"
Write-Output "Checkpoint dir: $ProjectRoot\data\manifests\checkpoints\adamm"
Write-Output ""
Write-Output "Monitor with:"
Write-Output "  Get-Content '$LogDir\training.log' -Wait -Tail 20"
Write-Output "Check if still running:"
Write-Output "  Get-Process -Id $($proc.Id)"
Write-Output "Stop safely (checkpoints are saved periodically, safe to interrupt):"
Write-Output "  Stop-Process -Id $($proc.Id)"
