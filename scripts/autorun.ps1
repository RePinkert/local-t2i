param([int]$Minutes = 360, [switch]$RunSpike, [int]$RestartMinutes = 30)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$wrapper = Join-Path $root 'scripts\adb.ps1'
$log = Join-Path $root 'artifacts\autorun.log'

function Invoke-Adb([string[]]$Rest, [int]$TimeoutSeconds = 60) {
    $job = Start-Job -ScriptBlock {
        param($script, $arguments)
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script @arguments 2>&1
    } -ArgumentList $wrapper, $Rest
    if (Wait-Job $job -Timeout $TimeoutSeconds) {
        $out = Receive-Job $job
    } else {
        Stop-Job $job
        $out = @('timeout')
    }
    Remove-Job $job -Force
    return @($out)
}

function Get-DeviceLines {
    $out = Invoke-Adb @('devices')
    return @($out | Select-Object -Skip 1 | Where-Object { $_ -match '\S' })
}

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\ensure-adb-key.ps1') | Out-Null
$deadline = (Get-Date).AddMinutes($Minutes)
$lastRestart = Get-Date
while ((Get-Date) -lt $deadline) {
    $lines = Get-DeviceLines
    $authorized = @($lines | Where-Object { $_ -match '\sdevice$' })
    if ($authorized.Count -gt 0) {
        $stamp = "[$(Get-Date -Format 'HH:mm:ss')] authorized: $($authorized -join ', ')"
        Add-Content -Path $log -Value $stamp
        Write-Output $stamp
        if ($RunSpike) {
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\spike.ps1') *>&1 |
                Tee-Object -FilePath (Join-Path $root 'artifacts\spike-run.log')
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\commit-result.ps1') *>&1 |
                Tee-Object -FilePath (Join-Path $root 'artifacts\commit-result.log')
            Write-Output "[$(Get-Date -Format 'HH:mm:ss')] spike finished"
        }
        exit 0
    }
    if (((Get-Date) - $lastRestart).TotalMinutes -ge $RestartMinutes) {
        $lastRestart = Get-Date
        Invoke-Adb @('kill-server') 30 | Out-Null
        Start-Sleep -Seconds 3
        Invoke-Adb @('start-server') 30 | Out-Null
        $stamp = "[$(Get-Date -Format 'HH:mm:ss')] adb server restarted to re-prompt the device"
        Add-Content -Path $log -Value $stamp
        Write-Output $stamp
    }
    Start-Sleep -Seconds 20
}
Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] TIMEOUT"
Write-Output 'TIMEOUT'
exit 1