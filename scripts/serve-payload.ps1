param(
    [int]$Port = 8099,
    [string]$MeshSubnet = '100.64.0.0/10',
    [switch]$Uninstall
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ruleName = 'at2i payload delivery'
$payload = Join-Path $root 'artifacts\payload'

$existing = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
if ($Uninstall) {
    if ($existing) {
        Remove-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        Write-Output "removed firewall rule $ruleName"
    } else {
        Write-Output "no firewall rule named $ruleName"
    }
    exit 0
}

python (Join-Path $root 'src\host\at2i\payload.py') --out $payload
if ($LASTEXITCODE -ne 0) { exit 1 }

if (-not $existing) {
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -RemoteAddress $MeshSubnet -Profile Any | Out-Null
    Write-Output "firewall rule added for $Port from $MeshSubnet (remove with scripts\serve-payload.ps1 -Uninstall)"
}

$address = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -like '100.*' } | Select-Object -First 1).IPAddress
if (-not $address) { $address = '127.0.0.1' }
Write-Output "serving $payload on port $Port"
Write-Output "tablet line:"
Write-Output "curl -fsSL http://$address`:$Port/standalone.sh -o `$HOME/s.sh && curl -fsSL http://$address`:$Port/weights.env -o `$HOME/w.env && sh `$HOME/s.sh http://$address`:$Port/payload.tar.gz http://$address`:$Port/weights.env"

python -m http.server $Port --bind 0.0.0.0 --directory $payload
exit $LASTEXITCODE