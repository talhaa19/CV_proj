$ErrorActionPreference = 'Stop'
$frontendRoot = $PSScriptRoot
$repositoryRoot = Split-Path -Parent $frontendRoot
$ownedBackend = $null
try {
    try {
        $null = Invoke-WebRequest 'http://127.0.0.1:8000/api/v1/system/health' -TimeoutSec 3
        Write-Host 'Using existing backend on 127.0.0.1:8000.'
    } catch {
        $pythonPath = Join-Path $repositoryRoot '.venv\Scripts\python.exe'
        if (!(Test-Path -LiteralPath $pythonPath)) { throw 'Project Python environment missing. Follow the repository README.' }
        $ownedBackend = Start-Process -FilePath $pythonPath -ArgumentList '-m','uvicorn','oncoscope.api.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $repositoryRoot -WindowStyle Hidden -PassThru
        $ready = $false
        for ($attempt = 0; $attempt -lt 40; $attempt++) {
            try { $null = Invoke-WebRequest 'http://127.0.0.1:8000/api/v1/system/health' -TimeoutSec 1; $ready = $true; break } catch { Start-Sleep -Milliseconds 500 }
        }
        if (!$ready) { throw 'Backend did not become ready. Check the Python environment.' }
    }
    Push-Location -LiteralPath $frontendRoot
    try { npm run dev -- --port 5173 --strictPort } finally { Pop-Location }
} finally {
    if ($ownedBackend -and !$ownedBackend.HasExited) { Stop-Process -Id $ownedBackend.Id }
}
