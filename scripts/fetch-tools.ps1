$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools'
$zipName = 'platform-tools_r37.0.3-win.zip'
$url = 'https://dl.google.com/android/repository/' + $zipName
$sha1 = '7fea85bc18d0480bc81d3603952d666f49496e5a'
$adb = Join-Path $tools 'platform-tools\adb.exe'

if (Test-Path $adb) {
    Write-Output "adb present: $adb"
    & $adb version
    exit 0
}

New-Item -ItemType Directory -Force -Path $tools | Out-Null
$zip = Join-Path $tools $zipName
Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
$got = (Get-FileHash $zip -Algorithm SHA1).Hash.ToLower()
if ($got -ne $sha1) {
    Remove-Item $zip -Force
    Write-Error "platform-tools sha1 mismatch: got $got want $sha1"
    exit 1
}
Write-Output "sha1 ok: $got"
Expand-Archive -Path $zip -DestinationPath $tools -Force
Remove-Item $zip -Force
Write-Output "sha256: $((Get-FileHash $adb -Algorithm SHA256).Hash.ToLower())"
& $adb version
