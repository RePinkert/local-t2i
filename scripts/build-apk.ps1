param(
    [ValidateSet('cpu', 'vulkan')]
    [string]$Runtime = 'vulkan'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools\apk'
$build = Join-Path $root 'artifacts\apk-build'

$javaHome = (Get-ChildItem (Join-Path $tools 'jdk17') -Directory | Select-Object -First 1).FullName
$buildTools = (Get-ChildItem (Join-Path $tools 'build-tools-34') -Directory | Select-Object -First 1).FullName
$platform = (Get-ChildItem (Join-Path $tools 'platform-35') -Directory | Select-Object -First 1).FullName
$androidJar = Join-Path $platform 'android.jar'
$aapt2 = Join-Path $buildTools 'aapt2.exe'
$d8 = Join-Path $buildTools 'd8.bat'
$apksigner = Join-Path $buildTools 'apksigner.bat'
$zipalign = Join-Path $buildTools 'zipalign.exe'
$keytool = Join-Path $javaHome 'bin\keytool.exe'
$javac = Join-Path $javaHome 'bin\javac.exe'

if (-not (Test-Path $androidJar)) { throw "android.jar missing at $androidJar" }
if (-not (Test-Path $aapt2)) { throw "aapt2 missing at $aapt2" }

$env:JAVA_HOME = $javaHome
$env:PATH = (Join-Path $javaHome 'bin') + ';' + $env:PATH

Remove-Item $build -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$build\res", "$build\classes", "$build\dex", "$build\gen" | Out-Null

$source = Join-Path $root 'src\apk\node'
$manifestRaw = Get-Content (Join-Path $source 'AndroidManifest.xml') -Raw -Encoding UTF8
$package = ([regex]::Match($manifestRaw, 'package="([^"\r\n]+)"')).Groups[1].Value
$appName = ([regex]::Match($manifestRaw, 'android:label="([^"\r\n]+)"')).Groups[1].Value

$assets = Join-Path $build 'assets'
New-Item -ItemType Directory -Force -Path $assets | Out-Null
Copy-Item (Join-Path $root 'src\device\index.html') (Join-Path $assets 'index.html') -Force
$runtimePath = Join-Path $root "artifacts\android-build\sd-cli-arm64-$Runtime"
if (-not (Test-Path $runtimePath)) {
    $runtimePath = Join-Path $root 'artifacts\android-build\sd-cli-arm64'
}
if (-not (Test-Path $runtimePath)) {
    throw 'the android runtime is missing, run scripts\build-android-runtime.ps1 first'
}
Copy-Item $runtimePath (Join-Path $assets 'sd') -Force
Write-Output "the runtime in the apk: $([math]::Round((Get-Item (Join-Path $assets 'sd')).Length/1MB,1)) MB"

& $aapt2 compile --dir (Join-Path $source 'res') -o (Join-Path $build 'res.zip')
if ($LASTEXITCODE -ne 0) { throw 'aapt2 compile failed' }
& $aapt2 link -o (Join-Path $build 'base.apk') -I $androidJar --manifest (Join-Path $source 'AndroidManifest.xml') --java (Join-Path $build 'gen') --min-sdk-version 26 --target-sdk-version 35 --version-code 15 --version-name 2.13 -A $assets (Join-Path $build 'res.zip')
if ($LASTEXITCODE -ne 0) { throw 'aapt2 link failed' }

$sources = Get-ChildItem $source -Recurse -Filter '*.java' | ForEach-Object { $_.FullName }
& $javac -encoding UTF-8 -source 8 -target 8 -bootclasspath $androidJar -cp $androidJar -d (Join-Path $build 'classes') $sources
if ($LASTEXITCODE -ne 0) { throw 'javac failed' }

$classFiles = Get-ChildItem (Join-Path $build 'classes') -Recurse -Filter '*.class' | ForEach-Object { $_.FullName }
& $d8 --lib $androidJar --min-api 26 --output (Join-Path $build 'dex') $classFiles
if ($LASTEXITCODE -ne 0) { throw 'd8 failed' }

$apk = Join-Path $build 'at2i-unsigned.apk'
Copy-Item (Join-Path $build 'base.apk') $apk -Force
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($apk, 'Update')
foreach ($old in @($zip.Entries)) {
  if ($old.FullName -like 'lib/*' -or $old.FullName -like '*.dex') {
    $old.Delete()
  }
}
foreach ($dex in Get-ChildItem (Join-Path $build 'dex') -Filter '*.dex') {
  $entry = $zip.CreateEntry($dex.Name)
  $stream = $entry.Open()
  $bytes = [System.IO.File]::ReadAllBytes($dex.FullName)
  $stream.Write($bytes, 0, $bytes.Length)
  $stream.Close()
}
$entry = $zip.CreateEntry('lib/arm64-v8a/libat2isd.so')
$stream = $entry.Open()
$bytes = [System.IO.File]::ReadAllBytes($runtimePath)
$stream.Write($bytes, 0, $bytes.Length)
$stream.Close()
Write-Output "the runtime ships as lib/arm64-v8a/libat2isd.so"

$hexDir = Join-Path $root 'artifacts\hexagon'
$hexNames = @()
if (Test-Path $hexDir) {
    $hexRuntime = Join-Path $hexDir 'sd-cli'
    if (Test-Path $hexRuntime) {
        $entry = $zip.CreateEntry('lib/arm64-v8a/libat2ihex.so')
        $stream = $entry.Open()
        $hexBytes = [System.IO.File]::ReadAllBytes($hexRuntime)
        $stream.Write($hexBytes, 0, $hexBytes.Length)
        $stream.Close()
        $hexNames += 'libat2ihex.so'
        Write-Output "the hexagon runtime ships as lib/arm64-v8a/libat2ihex.so"
    }
    foreach ($skel in Get-ChildItem $hexDir -Filter '*.so') {
        $entry = $zip.CreateEntry('lib/arm64-v8a/' + $skel.Name)
        $stream = $entry.Open()
        $skelBytes = [System.IO.File]::ReadAllBytes($skel.FullName)
        $stream.Write($skelBytes, 0, $skelBytes.Length)
        $stream.Close()
        $hexNames += $skel.Name
        Write-Output "the module ships as lib/arm64-v8a/$($skel.Name)"
    }
}
$zip.Dispose()

$shipped = [System.IO.Compression.ZipFile]::OpenRead($apk)
$libs = @($shipped.Entries | Where-Object { $_.FullName -like 'lib/*' })
foreach ($lib in $libs) {
  Write-Output "the apk ships $($lib.FullName) ($([math]::Round($lib.Length/1MB,1)) MB)"
}
$shipped.Dispose()
foreach ($lib in $libs) {
  $name = $lib.FullName.Substring($lib.FullName.LastIndexOf('/') + 1)
  if ($name -eq 'libat2isd.so') { continue }
  if ($hexNames -contains $name) { continue }
  throw "the apk carries an unexpected library $($lib.FullName)"
}
$runtimeEntry = @($libs | Where-Object { $_.FullName -eq 'lib/arm64-v8a/libat2isd.so' })
if ($runtimeEntry.Count -ne 1) {
  throw 'the apk must carry the runtime as lib/arm64-v8a/libat2isd.so'
}
$shippedSize = $runtimeEntry[0].Length
$wanted = (Get-Item $runtimePath).Length
if ($shippedSize -ne $wanted) {
  throw "the apk carries $shippedSize bytes but the runtime $runtimePath is $wanted bytes"
}
Write-Output "the runtime in the apk matches $runtimePath"

$keystore = Join-Path $root 'artifacts\keystore\debug.keystore'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $keystore) | Out-Null
if (-not (Test-Path $keystore)) {
  & $keytool -genkeypair -keystore $keystore -storepass android -keypass android -alias at2i -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=at2i, OU=dev, O=at2i, L=none, S=none, C=CN" | Out-Null
}
$aligned = Join-Path $build 'at2i-aligned.apk'
& $zipalign -f 4 $apk $aligned
if ($LASTEXITCODE -ne 0) { throw 'zipalign failed' }
$signed = Join-Path $root 'artifacts\at2i.apk'
& $apksigner sign --ks $keystore --ks-pass pass:android --key-pass pass:android --ks-key-alias at2i --out $signed $aligned
if ($LASTEXITCODE -ne 0) { throw 'apksigner failed' }
& $apksigner verify --verbose $signed | Select-Object -Last 3
$size = (Get-Item $signed).Length
if ($size -lt 10000) { throw "the signed apk is only $size bytes" }
Write-Output "the apk is $([math]::Round($size/1MB,1)) MB"
Write-Output "apk: $signed"
Write-Output "package: $package  label: $appName"
exit 0
