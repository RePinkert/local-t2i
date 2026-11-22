param(
    [string]$Apk = '',
    [string]$Serial = ''
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$adb = Join-Path $root 'tools\platform-tools\adb.exe'
$env:TEMP = Join-Path $root 'artifacts\tmp'
$env:TMP = $env:TEMP
$env:ADB_VENDOR_KEYS = Join-Path $root 'artifacts\adbhome\.android'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

function Invoke-Adb {
    param([string[]]$AdbArgs, [int]$Limit = 120)
    $call = Start-Job -ScriptBlock {
        param($exe, $arguments)
        & $exe @arguments 2>&1
    } -ArgumentList $adb, $AdbArgs
    if (Wait-Job $call -Timeout $Limit) {
        $out = Receive-Job $call
        Remove-Job $call -Force
        return $out
    }
    Stop-Job $call
    Remove-Job $call -Force
    return @()
}

if ($Apk -eq '') {
    Write-Output 'give the apk path, or nothing to just turn the gate off'
    Invoke-Adb @('shell', 'settings put global adb_install_need_confirm 0') | Out-Null
    Invoke-Adb @('shell', 'settings put secure install_via_usb 1') | Out-Null
    Write-Output 'the hyperos install gate is open now'
    exit 0
}

Invoke-Adb @('shell', 'settings put global adb_install_need_confirm 0') | Out-Null
Invoke-Adb @('shell', 'settings put secure install_via_usb 1') | Out-Null

$args = @('install', '-r', '-g')
if ($Serial -ne '') { $args += @('-s', $Serial) }
$args += $Apk
$out = Invoke-Adb @($args) -Limit 600
$text = ($out -join "`n").Trim()
Write-Output $text
if ($text -match 'Success') {
    Write-Output 'installed'
    exit 0
}
Write-Output 'the install did not go through'
exit 1
