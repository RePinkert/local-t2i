$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
python (Join-Path $root 'src\host\at2i\rehearse.py') $args
exit $LASTEXITCODE
