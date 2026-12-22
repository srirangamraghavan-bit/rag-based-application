# Run KLH Academic Rules Assistant Backend (FastAPI)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\backend"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
}
elseif (Get-Command "python" -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
}
else {
    $Candidate = "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe"
    if (Test-Path $Candidate) { $PythonExe = $Candidate } else { $PythonExe = "python" }
}

Write-Host "Using Python: $PythonExe" -ForegroundColor DarkGray
Write-Host "Starting FastAPI backend at http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $PythonExe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
