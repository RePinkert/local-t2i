$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$adbHome = Join-Path $root 'artifacts\adbhome'
$keyDir = Join-Path $adbHome '.android'
$key = Join-Path $keyDir 'adbkey'
New-Item -ItemType Directory -Force -Path $keyDir | Out-Null
if (Test-Path $key) {
    Write-Output "adb key present: $key"
    exit 0
}
$env:TEMP = Join-Path $root 'artifacts\tmp'
$env:TMP = $env:TEMP
$env:HOME = $adbHome
$env:ANDROID_SDK_HOME = $adbHome
$env:ANDROID_USER_HOME = $adbHome
$env:USERPROFILE = $adbHome
$env:ANDROID_VENDOR_KEYS = $keyDir
& (Join-Path $root 'tools\platform-tools\adb.exe') keygen $key | Out-Null
if (-not (Test-Path $key)) { Write-Error 'adb key generation failed'; exit 1 }
Write-Output "adb key created: $key"
