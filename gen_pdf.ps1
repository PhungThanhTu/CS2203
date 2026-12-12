# Regenerate PAPER/main.pdf (tables -> pdflatex -> bibtex -> pdflatex x2).
#
# Usage:
#   .\gen_pdf.ps1                  # regenerate tables, then the PDF
#   .\gen_pdf.ps1 -NoTables        # skip table regeneration
#   .\gen_pdf.ps1 -Open            # open the PDF when done
#   .\gen_pdf.ps1 -Python C:\path\to\python.exe
#
# Nothing here is tied to a particular machine: the Python interpreter and the
# TeX distribution are looked up (or passed explicitly).

param(
    [switch]$NoTables,
    [switch]$Open,
    [string]$Python = ""
)

$root = $PSScriptRoot
Set-Location $root

# --- Python ---------------------------------------------------------------
# Order: explicit -Python, the project's "cv" conda env, the active env, PATH.
if (-not $Python) {
    $candidates = @(
        (Join-Path $env:USERPROFILE ".conda\envs\cv\python.exe")
    )
    if ($env:CONDA_PREFIX) { $candidates += (Join-Path $env:CONDA_PREFIX "python.exe") }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    $Python = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}

# --- TeX ------------------------------------------------------------------
if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    $dirs = @(
        (Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\miktex\bin\x64"),
        "C:\Program Files\MiKTeX\miktex\bin\x64",
        "C:\Program Files\MiKTeX\miktex\bin"
    )
    foreach ($d in $dirs) {
        if (Test-Path (Join-Path $d "pdflatex.exe")) {
            $env:PATH = "$d;$env:PATH"
            break
        }
    }
}
if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    throw "pdflatex was not found. Install MiKTeX or TeX Live and put it on PATH."
}

if (-not $NoTables) {
    if ($Python -and (Test-Path $Python)) {
        Write-Host "==> make_tables.py" -ForegroundColor Cyan
        & $Python "PAPER/scripts/make_tables.py"
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "make_tables failed; using the existing generated files"
        }
    } else {
        Write-Warning "python was not found; skipping table regeneration"
    }
}

Push-Location (Join-Path $root "PAPER")
try {
    $tex = "main.tex"
    $log = "main.log"

    function Invoke-Pdflatex {
        & pdflatex -interaction=nonstopmode -halt-on-error $tex *> $null
        return $LASTEXITCODE
    }

    Write-Host "==> pdflatex (pass 1)" -ForegroundColor Cyan
    $code = Invoke-Pdflatex
    if ($code -ne 0) {
        Write-Host "pdflatex failed. First errors:" -ForegroundColor Red
        Select-String -Path $log -Pattern "^!|^l\.[0-9]+" |
            Select-Object -First 20 |
            ForEach-Object { $_.Line }
        throw "pdflatex failed (see PAPER/main.log)"
    }

    if (Test-Path "main.aux") {
        Write-Host "==> bibtex" -ForegroundColor Cyan
        & bibtex main *> $null
    }

    Write-Host "==> pdflatex (pass 2)" -ForegroundColor Cyan
    $code = Invoke-Pdflatex
    if ($code -ne 0) { throw "pdflatex failed on pass 2" }

    Write-Host "==> pdflatex (pass 3)" -ForegroundColor Cyan
    $code = Invoke-Pdflatex
    if ($code -ne 0) { throw "pdflatex failed on pass 3" }

    $pages = "?"
    $m = Select-String -Path $log -Pattern "Output written on main\.pdf \((\d+) pages?"
    if ($m) { $pages = $m.Matches[0].Groups[1].Value }

    $pdf = Join-Path $root "PAPER\main.pdf"
    Write-Host "PDF: $pdf ($pages pages)" -ForegroundColor Green

    if ($Open) { Start-Process $pdf }
} finally {
    Pop-Location
}
