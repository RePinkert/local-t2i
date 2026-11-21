param(
    [string]$Device = '100.78.146.50',
    [int]$Port = 8081,
    [string]$Token = '',
    [switch]$Stop
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$app = 'com.termux'
$deviceHome = '/data/data/com.termux/files/home/.local/at2i'
$adb = Join-Path $root 'tools\platform-tools\adb.exe'
$env:TEMP = Join-Path $root 'artifacts\tmp'
$env:TMP = $env:TEMP
$env:ADB_VENDOR_KEYS = Join-Path $root 'artifacts\adbhome\.android'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

function Stop-DeviceService {
    $listing = & $adb shell "run-as $app ps -A -o PID,ARGS" 2>&1
    foreach ($line in $listing) {
        if ($line -match '^\s*(\d+)\s+.*serve\.py') {
            & $adb shell "run-as $app kill $($Matches[1])" 2>&1 | Out-Null
        }
    }
    Start-Sleep -Seconds 3
}

if ($Stop) {
    Stop-DeviceService
    Write-Output 'the device service was asked to stop'
    exit 0
}

if ($Token -ne '') {
    & $adb shell "run-as $app sh -c 'mkdir -p /data/data/com.termux/files/home/.config/at2i && printf %s $Token > /data/data/com.termux/files/home/.config/at2i/token'" 2>&1 | Out-Null
    Write-Output "the token was stored on the device"
}

$source = Join-Path $root 'src\device\serve.py'
& $adb push $source /data/local/tmp/serve.py 2>&1 | Out-Null
& $adb shell "chmod 644 /data/local/tmp/serve.py" 2>&1 | Out-Null
& $adb shell "run-as $app sh -c 'cp /data/local/tmp/serve.py $deviceHome/serve.py && rm -f /data/local/tmp/serve.py'" 2>&1 | Out-Null

$measured = Join-Path $root 'artifacts\spike\summary.json'
if (Test-Path $measured) {
    & $adb push $measured /data/local/tmp/result.json 2>&1 | Out-Null
    & $adb shell "chmod 644 /data/local/tmp/result.json" 2>&1 | Out-Null
    & $adb shell "run-as $app sh -c 'cp /data/local/tmp/result.json $deviceHome/out/result.json && rm -f /data/local/tmp/result.json'" 2>&1 | Out-Null
    Write-Output 'the measured summary was put on the device'
}

$tokenFile = '/data/data/com.termux/files/home/.config/at2i/token'
Stop-DeviceService
& $adb shell "run-as $app sh -c 'export PATH=/data/data/com.termux/files/usr/bin:$PATH; cd $deviceHome && nohup python serve.py --port $Port --root $deviceHome --token-file $tokenFile > out/serve.log 2>&1 &'" 2>&1 | Out-Null
Start-Sleep -Seconds 5
Write-Output "the device service should now answer on http://$Device`:$Port/health"
& $adb shell "run-as $app sh -c 'tail -3 $deviceHome/out/serve.log'" 2>&1 | Out-String
exit 0