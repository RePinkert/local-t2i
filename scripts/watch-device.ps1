param([int]$Minutes = 45)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$adb = Join-Path $root 'tools\platform-tools\adb.exe'
$log = Join-Path $root 'artifacts\adb-watch.log'
$tmp = Join-Path $root 'artifacts\tmp'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp
$env:TMP = $tmp
$deadline = (Get-Date).AddMinutes($Minutes)
$last = ''
while ((Get-Date) -lt $deadline) {
    $lines = & $adb devices 2>&1 | Select-Object -Skip 1 | Where-Object { $_ -match '\S' }
    $now = ($lines -join ' | ').Trim()
    if ($now -ne $last) {
        $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $(if ($now) { $now } else { '<empty>' })
        Add-Content -Path $log -Value $line
        Write-Output $line
        $last = $now
    }
    if ($now -match '^\S+\s+device$') {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] AUTHORIZED"
        Write-Output 'AUTHORIZED'
        exit 0
    }
    Start-Sleep -Seconds 15
}
Add-Content -Path $log -Value "[$(Get-Date -Format 'HH:mm:ss')] TIMEOUT"
Write-Output 'TIMEOUT'
exit 1
