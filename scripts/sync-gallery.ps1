param(
    [int]$Limit = 12
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$env:TEMP = Join-Path $root 'artifacts\tmp'
$env:TMP = $env:TEMP
$env:ADB_VENDOR_KEYS = Join-Path $root 'artifacts\adbhome\.android'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
python (Join-Path $root 'src\host\at2i\gallery_sync.py') --limit $Limit
exit $LASTEXITCODE
