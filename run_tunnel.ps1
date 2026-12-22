# Start Cloudflare Tunnel (HTTPS) exposing your local FastAPI backend safely to Netlify
# Keep this terminal open while your Netlify site is being demonstrated.
$ErrorActionPreference = "Stop"

$CloudflaredExe = (Get-Command "cloudflared" -ErrorAction SilentlyContinue).Source
if (-not $CloudflaredExe) {
    foreach ($Candidate in @(
        "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
        "$env:ProgramFiles\cloudflared\cloudflared.exe"
    )) {
        if ($Candidate -and (Test-Path $Candidate)) {
            $CloudflaredExe = $Candidate
            break
        }
    }
}
if (-not $CloudflaredExe) {
    Write-Host "cloudflared is not installed yet." -ForegroundColor Yellow
    Write-Host "Install it once by running:" -ForegroundColor Cyan
    Write-Host "  winget install --id Cloudflare.cloudflared -e" -ForegroundColor White
    Write-Host "Then restart this terminal and run .\run_tunnel.ps1 again." -ForegroundColor Cyan
    exit 1
}

Write-Host "Using: $CloudflaredExe" -ForegroundColor DarkGray
Write-Host "Starting Cloudflare HTTPS Quick Tunnel -> http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Write-Host "Copy the generated https://xxxx.trycloudflare.com URL into Netlify's VITE_API_BASE_URL variable." -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the tunnel when your demo ends." -ForegroundColor DarkGray
& $CloudflaredExe tunnel --url http://127.0.0.1:8000
