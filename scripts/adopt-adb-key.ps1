param([string]$Source = 'C:\Users\28174\.android', [switch]$Force)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$target = Join-Path $root 'artifacts\adbhome\.android'
New-Item -ItemType Directory -Force -Path $target | Out-Null

$sourceKey = Join-Path $Source 'adbkey'
$sourcePub = Join-Path $Source 'adbkey.pub'
if (-not (Test-Path $sourceKey)) {
    Write-Error "no adb key at $sourceKey"
    exit 1
}

$targetKey = Join-Path $target 'adbkey'
if ((Test-Path $targetKey) -and -not $Force) {
    $same = (Get-FileHash $targetKey -Algorithm SHA256).Hash -eq (Get-FileHash $sourceKey -Algorithm SHA256).Hash
    if ($same) {
        Write-Output 'the project already uses that key'
        exit 0
    }
    Write-Output 'replacing the project key with the one the tablet trusts'
}

Copy-Item $sourceKey $targetKey -Force
if (Test-Path $sourcePub) {
    Copy-Item $sourcePub (Join-Path $target 'adbkey.pub') -Force
}

$fingerprint = ''
if (Test-Path (Join-Path $target 'adbkey.pub')) {
    $fingerprint = ((Get-Content (Join-Path $target 'adbkey.pub') -Raw).Trim() -split ' ')[-1]
}
Write-Output "adopted the key from $Source"
Write-Output "fingerprint: $fingerprint"
Write-Output "restart the adb server so it presents this key"
exit 0