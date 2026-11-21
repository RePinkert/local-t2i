$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$summary = Join-Path $root 'artifacts\spike\summary.json'
if (-not (Test-Path $summary)) {
    Write-Output 'no spike summary, nothing to record'
    exit 0
}
$verdictPath = Join-Path $root 'report\verdict.json'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\conclude.ps1') | Out-Null
if (-not (Test-Path $verdictPath)) {
    Write-Output 'no verdict, nothing to record'
    exit 0
}
$viable = (Get-Content $verdictPath -Raw | ConvertFrom-Json).viable
if ($null -eq $viable) {
    Write-Output 'verdict has no measurement, nothing to record'
    exit 0
}
Push-Location $root
git add report
if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
$staged = git diff --cached --name-only
if (-not $staged) {
    Write-Output 'report already recorded'
    Pop-Location
    exit 0
}
git commit -m "Record the spike result measured on the tablet"
$code = $LASTEXITCODE
Pop-Location
exit $code