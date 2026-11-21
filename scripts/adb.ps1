param(
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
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
$env:ANDROID_VENDOR_KEYS = Join-Path $adbHome '.android'
New-Item -ItemType Directory -Force -Path $env:ANDROID_VENDOR_KEYS | Out-Null
$adbExe = if ($env:AT2I_ADB_PS) { $env:AT2I_ADB_PS } elseif ($env:AT2I_ADB) { $env:AT2I_ADB } else { Join-Path $root 'tools\platform-tools\adb.exe' }
if (-not (Test-Path $adbExe)) { Write-Error "adb not found at $adbExe"; exit 1 }
& $adbExe @Rest
exit $LASTEXITCODE
