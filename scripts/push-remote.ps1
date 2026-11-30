param(
    [string]$Remote = "https://github.com/RePinkert/local-t2i.git",
    [string]$Branch = "main"
)
$ErrorActionPreference = "Stop"
$token = $env:AT2I_GITHUB_TOKEN
if (-not $token) {
    $file = Join-Path $PSScriptRoot ".....secretsgithub-token"
    if (-not (Test-Path $file)) {
        throw "no token: set AT2I_GITHUB_TOKEN or write $file"
    }
    $token = (Get-Content $file -Raw).Trim()
}
$url = "https://x-access-token:$token@github.com/RePinkert/local-t2i.git"
git -C (Join-Path $PSScriptRoot "..") push $url "HEAD:refs/heads/$Branch"
