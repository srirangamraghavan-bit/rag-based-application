# Run KLH Academic Rules Assistant Frontend (Vite + React)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\frontend"

Write-Host "Starting React frontend at http://localhost:5173 ..." -ForegroundColor Cyan
npm run dev
