param(
    [Parameter(Mandatory = $true)][string]$Prompt,
    [string]$Device = '100.78.146.50',
    [int]$Port = 8081,
    [string]$Token = '',
    [int]$Steps = 4,
    [int]$Seed = 42,
    [int]$Width = 512,
    [int]$Height = 512,
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if ($Out -eq '') {
    $Out = Join-Path $root ('artifacts\generated-{0}.png' -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$env:PYTHONPATH = Join-Path $root 'src\host'
$py = @"
import sys
sys.path.insert(0, r'$root\src\host')
from at2i import client
body, answer = client.generate(
    '$Device',
    '''$Prompt''',
    token='$Token',
    steps=$Steps,
    seed=$Seed,
    width=$Width,
    height=$Height,
    port=$Port,
)
open(r'$Out', 'wb').write(body)
print('saved', r'$Out', len(body), 'bytes')
"@
$py | Out-File -FilePath (Join-Path $root 'artifacts\generate-request.py') -Encoding UTF8
python (Join-Path $root 'artifacts\generate-request.py')
exit $LASTEXITCODE