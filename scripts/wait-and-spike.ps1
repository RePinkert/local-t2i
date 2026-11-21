param([int]$Minutes = 120, [int]$PollSeconds = 15)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$wrapper = Join-Path $root 'scripts\adb.ps1'
$log = Join-Path $root 'artifacts\wait-and-spike.log'

function Write-Log($message) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $message
    Add-Content -Path $log -Value $line
    Write-Output $line
}

function Get-ServerPid {
    $line = netstat -ano | Select-String 'LISTENING' | Select-String '127.0.0.1:5037' | Select-Object -First 1
    if (-not $line) { return 0 }
    $parts = ($line -split '\s+') | Where-Object { $_ }
    return [int]$parts[-1]
}

$deadline = (Get-Date).AddMinutes($Minutes)
while ((Get-Date) -lt $deadline) {
    $pid_ = Get-ServerPid
    if ($pid_ -gt 0) {
        $process = Get-Process -Id $pid_ -ErrorAction SilentlyContinue
        $path = ''
        if ($process -and $process.Path) { $path = $process.Path }
        Write-Log "an adb server is listening on 5037, pid $pid_ path $path"
        $devices = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper devices -l 2>&1
        $text = ($devices -join "`n")
        Write-Log ("devices: " + ($text -replace "`r?`n", ' | '))
        if ($text -match '(?m)^\S+\s+device\b') {
            Write-Log 'the tablet is authorized, starting the spike'
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\spike.ps1') 2>&1 | Tee-Object -FilePath (Join-Path $root 'artifacts\spike-from-wait.log')
            $code = $LASTEXITCODE
            Write-Log "spike finished with exit code $code"
            if (Test-Path (Join-Path $root 'artifacts\verdict.json')) {
                Write-Log 'a verdict exists, recording it'
                & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\commit-result.ps1') 2>&1 | Out-String | Write-Log
            }
            exit $code
        }
    }
    Start-Sleep -Seconds $PollSeconds
}
Write-Log 'TIMEOUT, no authorized tablet appeared'
exit 1