$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$out = Join-Path $root 'artifacts\doctor.json'
New-Item -ItemType Directory -Force -Path (Join-Path $root 'artifacts') | Out-Null
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\ensure-adb-key.ps1') | Out-Null
python (Join-Path $root 'src\host\at2i\doctor.py') --out $out
exit $LASTEXITCODE
