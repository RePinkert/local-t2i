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

function Invoke-Adb {
    param([string[]]$AdbArgs, [int]$TimeoutSeconds = 60)
    $call = Start-Job -ScriptBlock {
        param($exe, $arguments)
        & $exe @arguments 2>&1
    } -ArgumentList $adb, $AdbArgs
    if (Wait-Job $call -Timeout $TimeoutSeconds) {
        $out = Receive-Job $call
        Remove-Job $call -Force
        return $out
    }
    Stop-Job $call
    Remove-Job $call -Force
    return @()
}

function Stop-DeviceService {
    $listing = Invoke-Adb @('shell', "run-as $app ps -A -o PID,ARGS")
    foreach ($line in $listing) {
        if ($line -match '^\s*(\d+)\s+.*serve\.py') {
            Invoke-Adb @('shell', "run-as $app kill $($Matches[1])") | Out-Null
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
    Invoke-Adb @('shell', "run-as $app sh -c 'mkdir -p /data/data/com.termux/files/home/.config/at2i && printf %s $Token > /data/data/com.termux/files/home/.config/at2i/token'") | Out-Null
    Write-Output "the token was stored on the device"
}

$source = Join-Path $root 'src\device\serve.py'
Invoke-Adb @('push', $source, '/data/local/tmp/serve.py') | Out-Null
Invoke-Adb @('shell', 'chmod 644 /data/local/tmp/serve.py') | Out-Null
Invoke-Adb @('shell', "run-as $app sh -c 'cp /data/local/tmp/serve.py $deviceHome/serve.py && rm -f /data/local/tmp/serve.py'") | Out-Null

$measured = Join-Path $root 'artifacts\spike\summary.json'
if (Test-Path $measured) {
    Invoke-Adb @('push', $measured, '/data/local/tmp/result.json') | Out-Null
    Invoke-Adb @('shell', 'chmod 644 /data/local/tmp/result.json') | Out-Null
    Invoke-Adb @('shell', "run-as $app sh -c 'cp /data/local/tmp/result.json $deviceHome/out/result.json && rm -f /data/local/tmp/result.json'") | Out-Null
    Write-Output 'the measured summary was put on the device'
}

$tokenFile = '/data/data/com.termux/files/home/.config/at2i/token'
Stop-DeviceService
Invoke-Adb @('shell', "run-as $app sh -c 'export PATH=/data/data/com.termux/files/usr/bin:$PATH; cd $deviceHome && nohup python serve.py --port $Port --root $deviceHome --token-file $tokenFile > out/serve.log 2>&1 &'") | Out-Null
Start-Sleep -Seconds 5
Write-Output "the device service should now answer on http://$Device`:$Port/health"
Invoke-Adb @('shell', "run-as $app sh -c 'tail -3 $deviceHome/out/serve.log'") | Out-String
exit 0