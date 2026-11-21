param([Parameter(Mandatory = $true)][string]$Pairing, [string]$Code = '', [string]$Connect = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$wrapper = Join-Path $root 'scripts\adb.ps1'

if ($Pairing -like 'WIFI:*') {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper pair $Pairing
} elseif ($Code -ne '') {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper pair $Pairing $Code
} else {
    Write-Error 'give -Code, or pass the WIFI:T:ADB;... string straight from a qr code'
    exit 1
}
if ($LASTEXITCODE -ne 0) {
    Write-Error 'pairing failed, the pairing dialog port dies when the dialog closes, reopen it for a fresh one'
    exit 1
}
if ($Connect -eq '') { $Connect = $Pairing }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper connect $Connect
if ($LASTEXITCODE -ne 0) {
    Write-Error 'connect failed, the connect address differs from the pairing address'
    exit 1
}
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper devices -l
exit 0