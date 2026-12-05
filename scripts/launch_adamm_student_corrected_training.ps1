# Launches scripts/run_adamm_student_corrected_training.py as a genuinely
# detached process (same discipline as launch_adamm_training.ps1): must
# continue independently of this Claude Code session or its usage limit.
# Runs the correctness gate first (default), then the long corrected
# student-only training run reusing the existing frozen teacher.
#
# Usage: powershell -File scripts\launch_adamm_student_corrected_training.ps1 -TotalHours 3.0

param(
    [double]$TotalHours = 3.0,
    [int]$PatchSize = 64,
    [int]$BaseChannels = 16,
    [int]$NThreads = 4,
    [int]$Seed = 20261206
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Script = Join-Path $ProjectRoot "scripts\run_adamm_student_corrected_training.py"
$LogDir = Join-Path $ProjectRoot "artifacts\adamm_cpu"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$StdoutLog = Join-Path $LogDir "student_corrected_launcher_stdout.log"
$StderrLog = Join-Path $LogDir "student_corrected_launcher_stderr.log"

$ArgList = @(
    $Script,
    "--total-hours", $TotalHours,
    "--patch-size", $PatchSize,
    "--base-channels", $BaseChannels,
    "--n-threads", $NThreads,
    "--seed", $Seed
)

$proc = Start-Process -FilePath $Python -ArgumentList $ArgList -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $StdoutLog -RedirectStandardError $StderrLog `
    -WindowStyle Hidden -PassThru

Write-Output "Launched CORRECTED AdaMM student training as a detached process."
Write-Output "PID: $($proc.Id)"
Write-Output "Log (structured): $LogDir\student_corrected_training.log"
Write-Output "Stdout (raw): $StdoutLog"
Write-Output "Stderr (raw): $StderrLog"
Write-Output "Live progress JSONL: $LogDir\student_corrected_training_progress.jsonl"
Write-Output "Checkpoint dir: $ProjectRoot\data\manifests\checkpoints\adamm (run_id=student_corrected -- distinct from the archived student_main_* files)"
Write-Output ""
Write-Output "Monitor with:"
Write-Output "  Get-Content '$LogDir\student_corrected_training.log' -Wait -Tail 20"
Write-Output "Check if still running:"
Write-Output "  Get-Process -Id $($proc.Id)"
Write-Output "Stop safely (checkpoints are saved at completed-epoch boundaries, safe to interrupt):"
Write-Output "  Stop-Process -Id $($proc.Id)"
