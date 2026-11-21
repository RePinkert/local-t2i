$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$summary = Join-Path $root 'artifacts\spike\summary.json'
$reportDir = Join-Path $root 'report'
if (-not (Test-Path $summary)) {
    Write-Error 'no spike summary yet, run scripts\spike.ps1 first'
    exit 1
}
New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
$verdict = Join-Path $reportDir 'verdict.json'
$table = Join-Path $reportDir 'spike.md'
python (Join-Path $root 'src\host\at2i\verdict.py') --summary $summary --out $verdict
$verdictCode = $LASTEXITCODE
$hostLog = Join-Path $root 'artifacts\host\host-ref.log'
if (Test-Path $hostLog) {
    python (Join-Path $root 'src\host\at2i\report.py') --summary $summary --host-log $hostLog --verdict $verdict --out $table
} else {
    python (Join-Path $root 'src\host\at2i\report.py') --summary $summary --verdict $verdict --out $table
}
Write-Output "report: $table"
Write-Output "verdict: $verdict"
exit $verdictCode