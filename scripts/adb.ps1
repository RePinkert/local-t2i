param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$adbHome = Join-Path $root 'artifacts\adbhome'
$tmp = Join-Path $root 'artifacts\tmp'
New-Item -ItemType Directory -Force -Path $adbHome | Out-Null
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp
$env:TMP = $tmp
$env:HOME = $adbHome
$env:ANDROID_SDK_HOME = $adbHome
$env:ANDROID_USER_HOME = $adbHome
$env:USERPROFILE = $adbHome
& (Join-Path $root 'tools\platform-tools\adb.exe') @Rest
exit $LASTEXITCODE
