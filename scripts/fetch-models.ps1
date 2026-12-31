param(
    [string]$Id = '',
    [string]$LocalPath = '',
    [switch]$All
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$manifestPath = Join-Path $root 'models\models.manifest.json'
$manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json

$roleDir = @{
    'checkpoint' = 'checkpoints'
    'checkpoint-gguf' = 'checkpoints'
    'diffusion-model-gguf' = ''
    'text-encoder-gguf' = ''
    'tokenizer' = ''
    'vae' = 'vae'
    'lora' = 'loras'
}

function Get-EntryDir($entry) {
    $role = if ($entry.PSObject.Properties['role'] -and $entry.role) { [string]$entry.role } elseif ($entry.PSObject.Properties['type'] -and $entry.type) { [string]$entry.type } else { '' }
    $subdir = if ($role -and $roleDir.ContainsKey($role)) { $roleDir[$role] } else { '' }
    if ($subdir) {
        return (Join-Path $root (Join-Path 'models' $subdir))
    }
    return (Join-Path $root 'models')
}

function Get-Entry([string]$entryId) {
    $hit = $manifest.entries | Where-Object { $_.id -eq $entryId }
    if (-not $hit) { throw "unknown model id: $entryId" }
    return $hit
}

function Assert-Size([string]$path, $entry) {
    $prop = $entry.PSObject.Properties['size_bytes']
    if ($null -eq $prop) { return }
    $got = (Get-Item $path).Length
    $expected = [long]$entry.size_bytes
    if ($got -ne $expected) {
        throw "size mismatch for $path`n got  $got`n want $expected"
    }
}

function Assert-Hash([string]$path, [string]$expected) {
    $got = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
    if ($got -ne $expected) {
        throw "sha256 mismatch for $path`n got  $got`n want $expected"
    }
    Write-Output "sha256 ok: $got"
}

function Assert-Types([string]$path, $entry) {
    $fingerprint = $entry.PSObject.Properties['tensor_types']
    if ($null -eq $fingerprint) { return }
    $spec = ($entry.tensor_types.PSObject.Properties | ForEach-Object { "$($_.Name):$($_.Value)" }) -join ','
    & python (Join-Path $root 'scripts\gguf-types.py') --expect $path $spec
    if ($LASTEXITCODE -ne 0) { throw "tensor type fingerprint mismatch for $path" }
}

function Install-Local($entry, [string]$source) {
    if (-not (Test-Path $source)) { throw "local file missing: $source" }
    $dir = Get-EntryDir $entry
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $dest = Join-Path $dir $entry.file
    Copy-Item $source $dest -Force
    Assert-Size $dest $entry
    Assert-Hash $dest $entry.sha256
    Assert-Types $dest $entry
    Write-Output "installed: $dest"
}

function Fetch-Remote($entry) {
    $dir = Get-EntryDir $entry
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $dest = Join-Path $dir $entry.file
    if ((Test-Path $dest) -and ((Get-FileHash $dest -Algorithm SHA256).Hash.ToLower() -eq $entry.sha256)) {
        Write-Output "already present: $dest"
        return
    }
    $part = "$dest.part"
    & curl.exe -L --fail --retry 5 --retry-delay 3 --continue-at - -o $part $entry.url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $($entry.url)" }
    Assert-Size $part $entry
    Assert-Hash $part $entry.sha256
    Assert-Types $part $entry
    Move-Item -Path $part -Destination $dest -Force
    Write-Output "fetched: $dest"
}

if ($LocalPath -ne '') {
    $localIds = @($Id.Split(',') | Where-Object { $_ -ne '' })
    if ($localIds.Count -ne 1) { throw "-LocalPath needs exactly one -Id" }
    Install-Local (Get-Entry $localIds[0]) $LocalPath
    exit 0
}

if ($All) {
    $targets = $manifest.entries
} elseif ($Id -ne '') {
    $targets = $Id.Split(',') | Where-Object { $_ -ne '' } | ForEach-Object { Get-Entry $_ }
} else {
    Write-Output 'nothing selected, pass -Id <id> or -All'
    $manifest.entries | Select-Object id, role, size_bytes | Format-Table -AutoSize | Out-String -Width 120
    exit 0
}

foreach ($entry in $targets) {
    Fetch-Remote $entry
}
Write-Output 'done'
