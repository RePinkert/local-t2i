$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $root
python scripts\check.py
if ($LASTEXITCODE -ne 0) {
    Pop-Location
    exit 1
}
python -m pytest -q tests
$code = $LASTEXITCODE
Pop-Location
exit $code
