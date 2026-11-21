param([int]$Minutes = 60, [int]$PollSeconds = 5)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$wrapper = Join-Path $root 'scripts\adb.ps1'
$log = Join-Path $root 'artifacts\usb-watch.log'
$instance = 'USB\VID_2717&PID_FF48\B0B9A45B'

function Get-Topology {
    try {
        $device = Get-PnpDevice -InstanceId $instance -ErrorAction Stop
    } catch {
        return $null
    }
    $parent = (Get-PnpDeviceProperty -InstanceId $instance -KeyName 'DEVPKEY_Device_Parent' -ErrorAction SilentlyContinue).Data
    $location = (Get-PnpDeviceProperty -InstanceId $instance -KeyName 'DEVPKEY_Device_LocationInfo' -ErrorAction SilentlyContinue).Data
    return [pscustomobject]@{ Status = $device.Status; Parent = $parent; Location = $location }
}

function Get-Authorized {
    $out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper devices 2>&1
    return @($out | Where-Object { $_ -match '\sdevice\s*$' }).Count -gt 0
}

$deadline = (Get-Date).AddMinutes($Minutes)
$last = ''
while ((Get-Date) -lt $deadline) {
    $topology = Get-Topology
    if ($topology) {
        $key = "$($topology.Parent)|$($topology.Location)"
        if ($key -ne $last) {
            $line = "[{0}] parent={1} location={2}" -f (Get-Date -Format 'HH:mm:ss'), $topology.Parent, $topology.Location
            Add-Content -Path $log -Value $line
            Write-Output $line
            $last = $key
            if ($topology.Parent -match 'ROOT_HUB') {
                & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper kill-server 2>&1 | Out-Null
                Start-Sleep -Seconds 2
                & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper start-server 2>&1 | Out-Null
                Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] direct port detected, handshake retriggered"
                Write-Output 'direct port detected, handshake retriggered'
            }
        }
    }
    if (Get-Authorized) {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] AUTHORIZED"
        Write-Output 'AUTHORIZED'
        exit 0
    }
    Start-Sleep -Seconds $PollSeconds
}
Write-Output 'TIMEOUT'
exit 1