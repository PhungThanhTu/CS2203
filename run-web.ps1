<#
.SYNOPSIS
  Start the Ada-CM web demo: the Python API and the Next.js frontend.

.DESCRIPTION
  The API serves the published checkpoints on port 8888 (8000 and 8080 are
  reserved by Windows on this machine). The site runs on 3000.

  First run installs the frontend dependencies, builds it and warms the model
  caches; later runs only start the two processes.

.EXAMPLE
  .\run-web.ps1                # build if needed, start both, open the browser
  .\run-web.ps1 -Dev           # next dev instead of a production build
  .\run-web.ps1 -Rebuild       # force a fresh next build
  .\run-web.ps1 -SkipWarmup    # do not pre-download checkpoints
  .\run-web.ps1 -Stop          # stop whatever listens on 8888 / 3000
#>
[CmdletBinding()]
param(
    [switch]$Dev,
    [switch]$Rebuild,
    [switch]$SkipWarmup,
    [switch]$Stop,
    [int]$ApiPort = 8888,
    [int]$WebPort = 3000,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$frontend = Join-Path $root "web\frontend"
$logs = Join-Path $root "web\.logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Get-ListenPid([int]$port) {
    (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
}

function Stop-Port([int]$port) {
    $pids = Get-ListenPid $port
    if (-not $pids) {
        Write-Host "  nothing listening on $port"
        return
    }
    foreach ($processId in $pids) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
        Write-Host "  stopped PID $processId on port $port"
    }
}

function Wait-Http([string]$url, [int]$seconds = 90) {
    for ($i = 0; $i -lt $seconds; $i++) {
        try {
            $res = Invoke-WebRequest -UseBasicParsing -Uri $url -TimeoutSec 3
            if ($res.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Seconds 1
    }
    return $false
}

if ($Stop) {
    Write-Host "Stopping the demo"
    Stop-Port $ApiPort
    Stop-Port $WebPort
    exit 0
}

# --- python ---------------------------------------------------------------
# Prefer an env literally named "cv"; the shell may sit in base or another env.
if (-not $Python) {
    $candidates = @()
    if ($env:CONDA_PREFIX -and (Split-Path $env:CONDA_PREFIX -Leaf) -eq "cv") {
        $candidates += (Join-Path $env:CONDA_PREFIX "python.exe")
    }
    $candidates += @(
        (Join-Path $env:USERPROFILE ".conda\envs\cv\python.exe"),
        "C:\ProgramData\miniconda3\envs\cv\python.exe",
        (Join-Path $env:USERPROFILE "miniconda3\envs\cv\python.exe"),
        (Join-Path $env:USERPROFILE "anaconda3\envs\cv\python.exe")
    )
    $Python = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "the cv env python was not found. Pass -Python <path\to\python.exe>."
}

$npm = (Get-Command npm.cmd -ErrorAction SilentlyContinue)
if (-not $npm) { $npm = Get-Command npm -ErrorAction SilentlyContinue }
if (-not $npm) { throw "npm not found; install Node.js first." }

Write-Host ""
Write-Host "Ada-CM web demo" -ForegroundColor Cyan
Write-Host "  python : $Python"
Write-Host "  api    : http://127.0.0.1:$ApiPort"
Write-Host "  site   : http://localhost:$WebPort"
Write-Host ""

# --- API ------------------------------------------------------------------
if (Get-ListenPid $ApiPort) {
    Write-Host "API already running on port $ApiPort" -ForegroundColor Yellow
} else {
    if (-not $SkipWarmup) {
        Write-Host "Warming model caches (first run downloads the checkpoints)..." -ForegroundColor DarkGray
        & $Python -m web.api.warmup
        if ($LASTEXITCODE -ne 0) { throw "warmup failed" }
    }
    Write-Host "Starting the API..." -ForegroundColor Green
    Start-Process -FilePath $Python `
        -ArgumentList @("-m", "uvicorn", "web.api.app:app",
                        "--host", "127.0.0.1", "--port", "$ApiPort",
                        "--log-level", "warning") `
        -WorkingDirectory $root `
        -RedirectStandardOutput (Join-Path $logs "api.out.log") `
        -RedirectStandardError (Join-Path $logs "api.err.log") `
        -WindowStyle Hidden | Out-Null
    if (-not (Wait-Http "http://127.0.0.1:$ApiPort/api/health" 90)) {
        throw "the API did not answer on port $ApiPort; see web\.logs\api.err.log"
    }
    Write-Host "  API is up" -ForegroundColor Green
}

# --- frontend -------------------------------------------------------------
Push-Location $frontend
try {
    if (-not (Test-Path "node_modules")) {
        Write-Host "Installing frontend dependencies (npm install)..." -ForegroundColor DarkGray
        & $npm.Source install --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
    }

    if ($ApiPort -ne 8888) {
        # next inlines NEXT_PUBLIC_API at build time, so a custom port needs a build
        $env:NEXT_PUBLIC_API = "http://127.0.0.1:$ApiPort"
        $Rebuild = $true
    }

    if ($Dev) {
        if (Get-ListenPid $WebPort) {
            Write-Host "Site already running on port $WebPort" -ForegroundColor Yellow
        } else {
            Write-Host "Starting next dev..." -ForegroundColor Green
            Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" `
                -WorkingDirectory $frontend -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $logs "web.out.log") `
                -RedirectStandardError (Join-Path $logs "web.err.log") | Out-Null
        }
    } else {
        if ($Rebuild -or -not (Test-Path ".next")) {
            Write-Host "Building the site (npm run build)..." -ForegroundColor DarkGray
            & $npm.Source run build
            if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
        }
        if (Get-ListenPid $WebPort) {
            Write-Host "Site already running on port $WebPort" -ForegroundColor Yellow
        } else {
            Write-Host "Starting next start..." -ForegroundColor Green
            Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run start" `
                -WorkingDirectory $frontend -WindowStyle Hidden `
                -RedirectStandardOutput (Join-Path $logs "web.out.log") `
                -RedirectStandardError (Join-Path $logs "web.err.log") | Out-Null
        }
    }
} finally {
    Pop-Location
}

if (-not (Wait-Http "http://localhost:$WebPort/train" 120)) {
    throw "the site did not answer on port $WebPort; see web\.logs\web.err.log"
}

Write-Host ""
Write-Host "Ready: http://localhost:$WebPort" -ForegroundColor Green
Write-Host "Logs : web\.logs\api.err.log, web\.logs\web.err.log" -ForegroundColor DarkGray
Write-Host "Stop : .\run-web.ps1 -Stop" -ForegroundColor DarkGray
Start-Process "http://localhost:$WebPort" | Out-Null
