param(
    [Parameter(Mandatory = $true)][string]$Pairing,
    [Parameter(Mandatory = $true)][string]$Code,
    [string]$Connect = ''
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$wrapper = Join-Path $root 'scripts\adb.ps1'
if ($Connect -eq '') { $Connect = $Pairing }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper pair $Pairing $Code
if ($LASTEXITCODE -ne 0) {
    Write-Error 'pairing failed, check the code and that wireless debugging is on'
    exit 1
}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper connect $Connect
if ($LASTEXITCODE -ne 0) {
    Write-Error 'connect failed, the connect address differs from the pairing address'
    exit 1
}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper devices -l
exit 0