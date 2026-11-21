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

$deadline = (Get-Date).AddMinutes($Minutes)
$seen = ''
while ((Get-Date) -lt $deadline) {
    $call = Start-Job -ScriptBlock {
        param($wrapper)
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $wrapper devices -l 2>&1
    } -ArgumentList $wrapper
    if (Wait-Job $call -Timeout 45) {
        $devices = Receive-Job $call
    } else {
        Stop-Job $call
        $devices = @('adb call timed out')
    }
    Remove-Job $call -Force
    $text = ($devices -join "`n")
    $states = ($text -split "`n" | Where-Object { $_ -match '\S+\s+(device|unauthorized|offline)\b' }) -join ' | '
    if ($states -ne $seen) {
        Write-Log "devices: $states"
        $seen = $states
    }
    if ($text -match '(?m)^\S+\s+device\b') {
        Write-Log 'the tablet is authorized, starting the spike'
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\spike.ps1') 2>&1 |
            Tee-Object -FilePath (Join-Path $root 'artifacts\spike-from-wait.log')
        $code = $LASTEXITCODE
        Write-Log "spike finished with exit code $code"
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'scripts\commit-result.ps1') 2>&1 |
            ForEach-Object { Write-Log $_ }
        exit $code
    }
    Start-Sleep -Seconds $PollSeconds
}
Write-Log 'TIMEOUT, no authorized tablet appeared'
exit 1