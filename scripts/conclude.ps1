param(
    [string]$Summary = '',
    [string]$ReportDir = '',
    [string]$HostLog = ''
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if ($Summary -eq '') { $Summary = Join-Path $root 'artifacts\spike\summary.json' }
if ($ReportDir -eq '') { $ReportDir = Join-Path $root 'report' }
if ($HostLog -eq '') { $HostLog = Join-Path $root 'artifacts\host\host-ref.log' }
if (-not (Test-Path $Summary)) {
    Write-Error "no spike summary at $Summary, run scripts\spike.ps1 first"
    exit 1
}
New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
$verdict = Join-Path $ReportDir 'verdict.json'
$table = Join-Path $ReportDir 'spike.md'
python (Join-Path $root 'src\host\at2i\verdict.py') --summary $Summary --out $verdict
$verdictCode = $LASTEXITCODE
if (Test-Path $HostLog) {
    python (Join-Path $root 'src\host\at2i\report.py') --summary $Summary --host-log $HostLog --verdict $verdict --out $table
} else {
    python (Join-Path $root 'src\host\at2i\report.py') --summary $Summary --verdict $verdict --out $table
}
Write-Output "report: $table"
Write-Output "verdict: $verdict"
exit $verdictCode