param(
    [string]$Host = '100.78.146.50',
    [int]$Port = 8081,
    [string]$Token = '',
    [switch]$Stop
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$app = 'com.termux'
$home = '/data/data/com.termux/files/home/.local/at2i'
$adb = Join-Path $root 'tools\platform-tools\adb.exe'
$env:TEMP = Join-Path $root 'artifacts\tmp'
$env:TMP = $env:TEMP
$env:ADB_VENDOR_KEYS = Join-Path $root 'artifacts\adbhome\.android'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

if ($Stop) {
    & $adb shell "run-as $app sh -c 'pkill -f serve.py'" 2>&1 | Out-Null
    Write-Output 'the device service was asked to stop'
    exit 0
}

if ($Token -ne '') {
    & $adb shell "run-as $app sh -c 'mkdir -p /data/data/com.termux/files/home/.config/at2i && printf %s $Token > /data/data/com.termux/files/home/.config/at2i/token'" 2>&1 | Out-Null
    Write-Output "the token was stored on the device"
}

& $adb shell "run-as $app sh -c 'export PATH=/data/data/com.termux/files/usr/bin:$PATH; cd $home && nohup python serve.py --port $Port --root $home > out/serve.log 2>&1 &'" 2>&1 | Out-Null
Start-Sleep -Seconds 5
Write-Output "the device service should now answer on http://$Host`:$Port/health"
& $adb shell "run-as $app sh -c 'tail -3 $home/out/serve.log'" 2>&1 | Out-String
exit 0