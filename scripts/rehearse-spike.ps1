$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
python (Join-Path $root 'src\host\at2i\rehearse.py') $args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$rehearsal = Join-Path $root 'artifacts\rehearsal'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\conclude.ps1') `
    -Summary (Join-Path $rehearsal 'project\artifacts\spike\summary.json') `
    -ReportDir (Join-Path $rehearsal 'project\report') `
    -HostLog (Join-Path $rehearsal 'project\artifacts\host\host-ref.log')
exit $LASTEXITCODE