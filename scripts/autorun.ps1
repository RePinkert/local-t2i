param([int]$Minutes = 360, [switch]$RunSpike)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$adb = Join-Path $root 'tools\platform-tools\adb.exe'
$tmp = Join-Path $root 'artifacts\tmp'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp
$env:TMP = $tmp
$log = Join-Path $root 'artifacts\autorun.log'
$deadline = (Get-Date).AddMinutes($Minutes)
$lastRestart = Get-Date
while ((Get-Date) -lt $deadline) {
    $lines = & $adb devices 2>&1 | Select-Object -Skip 1 | Where-Object { $_ -match '\S' }
    $authorized = @($lines | Where-Object { $_ -match '\sdevice$' })
    if ($authorized.Count -gt 0) {
        $stamp = "[$(Get-Date -Format 'HH:mm:ss')] authorized: $($authorized -join ', ')"
        Add-Content -Path $log -Value $stamp
        Write-Output $stamp
        if ($RunSpike) {
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\spike.ps1') *>&1 |
                Tee-Object -FilePath (Join-Path $root 'artifacts\spike-run.log')
            Write-Output "[$(Get-Date -Format 'HH:mm:ss')] spike finished"
        }
        exit 0
    }
    if (((Get-Date) - $lastRestart).TotalMinutes -ge 4) {
        $lastRestart = Get-Date
        & $adb kill-server 2>&1 | Out-Null
        Start-Sleep -Seconds 3
        & $adb start-server 2>&1 | Out-Null
        $stamp = "[$(Get-Date -Format 'HH:mm:ss')] adb server restarted to re-prompt the device"
        Add-Content -Path $log -Value $stamp
        Write-Output $stamp
    }
    Start-Sleep -Seconds 20
}
Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] TIMEOUT"
Write-Output 'TIMEOUT'
exit 1
