param(
    [ValidateSet('cpu', 'vulkan')]
    [string]$Runtime = 'vulkan',
    [string]$ToolsRoot = '',
    [string]$RuntimeRoot = '',
    [switch]$Debug
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = if ($ToolsRoot) { $ToolsRoot } else { Join-Path $root 'tools\apk' }
if (-not (Test-Path $tools)) {
    $fallbackTools = Join-Path (Split-Path -Parent (Split-Path -Parent $root)) 'android-t2i\tools\apk'
    if (Test-Path $fallbackTools) { $tools = $fallbackTools }
}
$rtRoot = if ($RuntimeRoot) { $RuntimeRoot } else { Join-Path $root 'artifacts' }
if (-not (Test-Path (Join-Path $rtRoot 'android-build'))) {
    $fallbackRt = Join-Path (Split-Path -Parent (Split-Path -Parent $root)) 'android-t2i\artifacts'
    if (Test-Path (Join-Path $fallbackRt 'android-build')) { $rtRoot = $fallbackRt }
}
$build = Join-Path $root 'artifacts\apk-build'
$aarDir = Join-Path $root 'artifacts\aar'
New-Item -ItemType Directory -Force -Path (Join-Path $aarDir 'deps') | Out-Null

$javaHome = (Get-ChildItem (Join-Path $tools 'jdk17') -Directory | Select-Object -First 1).FullName
$buildTools = (Get-ChildItem (Join-Path $tools 'build-tools-34') -Directory | Select-Object -First 1).FullName
$platform = (Get-ChildItem (Join-Path $tools 'platform-35') -Directory | Select-Object -First 1).FullName
$androidJar = Join-Path $platform 'android.jar'
$aapt2 = Join-Path $buildTools 'aapt2.exe'
$d8 = Join-Path $buildTools 'd8.bat'
$apksigner = Join-Path $buildTools 'apksigner.bat'
$keytool = Join-Path $javaHome 'bin\keytool.exe'
$javac = Join-Path $javaHome 'bin\javac.exe'

if (-not (Test-Path $androidJar)) { throw "android.jar missing at $androidJar" }
if (-not (Test-Path $aapt2)) { throw "aapt2 missing at $aapt2" }

$env:JAVA_HOME = $javaHome
$env:PATH = (Join-Path $javaHome 'bin') + ';' + $env:PATH

$aarMap = @{
    (Join-Path $aarDir 'executorch-android-vulkan-1.7.0.aar') = 'https://repo1.maven.org/maven2/org/pytorch/executorch-android-vulkan/1.7.0/executorch-android-vulkan-1.7.0.aar'
    (Join-Path $aarDir 'deps\fbjni-0.7.0.aar') = 'https://repo1.maven.org/maven2/com/facebook/fbjni/fbjni/0.7.0/fbjni-0.7.0.aar'
    (Join-Path $aarDir 'deps\kotlin-stdlib-1.9.23.jar') = 'https://repo1.maven.org/maven2/org/jetbrains/kotlin/kotlin-stdlib/1.9.23/kotlin-stdlib-1.9.23.jar'
    (Join-Path $aarDir 'deps\nativeloader-0.10.5.jar') = 'https://repo1.maven.org/maven2/com/facebook/soloader/nativeloader/0.10.5/nativeloader-0.10.5.jar'
}
foreach ($kv in $aarMap.GetEnumerator()) {
    if (-not (Test-Path $kv.Key)) {
        Write-Output "downloading $(Split-Path -Leaf $kv.Key)"
        Invoke-WebRequest -Uri $kv.Value -OutFile $kv.Key -UseBasicParsing
    }
}

Remove-Item $build -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path "$build\res", "$build\classes", "$build\dex", "$build\gen", "$build\libs", "$build\so" | Out-Null

$source = Join-Path $root 'src\apk\node'
$manifestSrc = Join-Path $source 'AndroidManifest.xml'
$manifestRaw = Get-Content $manifestSrc -Raw -Encoding UTF8
$package = ([regex]::Match($manifestRaw, 'package="([^"\r\n]+)"')).Groups[1].Value
$appName = ([regex]::Match($manifestRaw, 'android:label="([^"\r\n]+)"')).Groups[1].Value
$manifestUsed = Join-Path $build 'AndroidManifest.xml'
if ($Debug) {
    $debugXml = $manifestRaw -replace '<application', '<application android:debuggable="true"'
    [System.IO.File]::WriteAllText($manifestUsed, $debugXml, [System.Text.UTF8Encoding]::new($false))
} else {
    Copy-Item $manifestSrc $manifestUsed -Force
}

$assets = Join-Path $build 'assets'
New-Item -ItemType Directory -Force -Path $assets | Out-Null
Copy-Item (Join-Path $root 'src\device\index.html') (Join-Path $assets 'index.html') -Force
$nodeAssets = Join-Path $source 'assets'
if (Test-Path $nodeAssets) {
    Copy-Item (Join-Path $nodeAssets '*') $assets -Recurse -Force
}
$runtimePath = Join-Path $rtRoot "android-build\sd-cli-arm64-$Runtime"
if (-not (Test-Path $runtimePath)) {
    $runtimePath = Join-Path $rtRoot 'android-build\sd-cli-arm64'
}
if (-not (Test-Path $runtimePath)) {
    throw 'the android runtime is missing, run scripts\build-android-runtime.ps1 first'
}
Copy-Item $runtimePath (Join-Path $assets 'sd') -Force
Write-Output "the runtime in the apk: $([math]::Round((Get-Item (Join-Path $assets 'sd')).Length/1MB,1)) MB"

& $aapt2 compile --dir (Join-Path $source 'res') -o (Join-Path $build 'res.zip')
if ($LASTEXITCODE -ne 0) { throw 'aapt2 compile failed' }
& $aapt2 link -o (Join-Path $build 'base.apk') -I $androidJar --manifest $manifestUsed --java (Join-Path $build 'gen') --min-sdk-version 28 --target-sdk-version 35 -A $assets (Join-Path $build 'res.zip')
if ($LASTEXITCODE -ne 0) { throw 'aapt2 link failed' }

Add-Type -AssemblyName System.IO.Compression.FileSystem
function Extract-Aar($aarPath, $jarOut, $soOutDir) {
    $z = [System.IO.Compression.ZipFile]::OpenRead($aarPath)
    foreach ($e in $z.Entries) {
        if ($e.FullName -eq 'classes.jar') {
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $jarOut, $true)
        } elseif ($e.FullName -like 'jni/arm64-v8a/*.so') {
            $dst = Join-Path $soOutDir (Split-Path -Leaf $e.FullName)
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dst, $true)
        }
    }
    $z.Dispose()
}

$etJar = Join-Path $build 'libs\et-classes.jar'
$fbjniJar = Join-Path $build 'libs\fbjni-classes.jar'
$kotlinJar = Join-Path $aarDir 'deps\kotlin-stdlib-1.9.23.jar'
$nlJar = Join-Path $aarDir 'deps\nativeloader-0.10.5.jar'
$soDir = Join-Path $build 'so'
Extract-Aar (Join-Path $aarDir 'executorch-android-vulkan-1.7.0.aar') $etJar $soDir
Extract-Aar (Join-Path $aarDir 'deps\fbjni-0.7.0.aar') $fbjniJar $soDir

$ndkDir = Get-ChildItem (Join-Path $tools 'ndk') -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
if (-not $ndkDir) { throw 'Android NDK missing under tools\apk\ndk' }
$ndkBin = Join-Path $ndkDir.FullName 'toolchains\llvm\prebuilt\windows-x86_64\bin'
$clangxx = Join-Path $ndkBin 'aarch64-linux-android28-clang++.cmd'
$compilerSo = Join-Path $soDir 'libat2i_compiler.so'
& $clangxx -O3 -std=c++17 -shared -fPIC "-Wl,-z,max-page-size=16384" (Join-Path $source 'jni\at2i_compiler_core.cpp') (Join-Path $source 'jni\at2i_compiler_jni.cpp') -lz -llog -o $compilerSo
if ($LASTEXITCODE -ne 0) { throw 'libat2i_compiler.so build failed' }
Write-Output "built libat2i_compiler.so ($([math]::Round((Get-Item $compilerSo).Length/1KB,1)) KB)"

$sources = Get-ChildItem (Join-Path $source 'com') -Recurse -Filter '*.java' | ForEach-Object { $_.FullName }
$cp = ($androidJar, $etJar, $fbjniJar, $kotlinJar, $nlJar) -join ';'
& $javac -encoding UTF-8 -source 11 -target 11 -cp $cp -d (Join-Path $build 'classes') $sources
if ($LASTEXITCODE -ne 0) { throw 'javac failed' }

$jarTool = Join-Path $javaHome 'bin\jar.exe'
$appJar = Join-Path $build 'libs\app-classes.jar'
& $jarTool cf $appJar -C (Join-Path $build 'classes') .
if ($LASTEXITCODE -ne 0) { throw 'jar failed' }
& $d8 --lib $androidJar --min-api 28 --output (Join-Path $build 'dex') $appJar $etJar $fbjniJar $kotlinJar $nlJar
if ($LASTEXITCODE -ne 0) { throw 'd8 failed' }

$apk = Join-Path $build 'at2i-unsigned.apk'
Copy-Item (Join-Path $build 'base.apk') $apk -Force
$zip = [System.IO.Compression.ZipFile]::Open($apk, 'Update')
foreach ($old in @($zip.Entries)) {
    if ($old.FullName -like 'lib/*' -or $old.FullName -like '*.dex') {
        $old.Delete()
    }
}
foreach ($dex in Get-ChildItem (Join-Path $build 'dex') -Filter '*.dex') {
    $entry = $zip.CreateEntry($dex.Name, [System.IO.Compression.CompressionLevel]::Optimal)
    $stream = $entry.Open()
    $bytes = [System.IO.File]::ReadAllBytes($dex.FullName)
    $stream.Write($bytes, 0, $bytes.Length)
    $stream.Close()
}

function Add-StoredLib($z, $filePath, $libName) {
    $entry = $z.CreateEntry("lib/arm64-v8a/$libName", [System.IO.Compression.CompressionLevel]::NoCompression)
    $stream = $entry.Open()
    $bytes = [System.IO.File]::ReadAllBytes($filePath)
    $stream.Write($bytes, 0, $bytes.Length)
    $stream.Close()
}

$vkNames = @()
Add-StoredLib $zip $runtimePath 'libat2isd.so'
foreach ($vkSo in Get-ChildItem $soDir -Filter '*.so') {
    Add-StoredLib $zip $vkSo.FullName $vkSo.Name
    $vkNames += $vkSo.Name
}
$hexNames = @()
$hexDir = Join-Path $rtRoot 'hexagon'
$hexDirLocal = Join-Path $root 'artifacts\hexagon'
if (Test-Path $hexDirLocal) { $hexDir = $hexDirLocal }
if (Test-Path $hexDir) {
    $hexRuntime = Join-Path $hexDir 'sd-cli'
    if (Test-Path $hexRuntime) {
        Add-StoredLib $zip $hexRuntime 'libat2ihex.so'
        $hexNames += 'libat2ihex.so'
    }
    foreach ($skel in Get-ChildItem $hexDir -Filter '*.so') {
        Add-StoredLib $zip $skel.FullName $skel.Name
        $hexNames += $skel.Name
    }
}
$zip.Dispose()

$shipped = [System.IO.Compression.ZipFile]::OpenRead($apk)
$libs = @($shipped.Entries | Where-Object { $_.FullName -like 'lib/*' })
$shipped.Dispose()
foreach ($lib in $libs) {
    $name = $lib.FullName.Substring($lib.FullName.LastIndexOf('/') + 1)
    if ($name -eq 'libat2isd.so') { continue }
    if ($hexNames -contains $name) { continue }
    if ($vkNames -contains $name) { continue }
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

$aligned = Join-Path $build 'at2i-aligned.apk'
python (Join-Path $root 'scripts\align_apk_16k.py') $apk $aligned
if ($LASTEXITCODE -ne 0) { throw '16KB alignment failed' }

$keystore = Join-Path $root 'artifacts\keystore\debug.keystore'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $keystore) | Out-Null
if (-not (Test-Path $keystore)) {
    & $keytool -genkeypair -keystore $keystore -storepass android -keypass android -alias at2i -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=at2i, OU=dev, O=at2i, L=none, S=none, C=CN" | Out-Null
}
$signed = Join-Path $root 'artifacts\at2i.apk'
& $apksigner sign --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled true --ks $keystore --ks-pass pass:android --key-pass pass:android --ks-key-alias at2i --out $signed $aligned
if ($LASTEXITCODE -ne 0) { throw 'apksigner failed' }
& $apksigner verify --verbose $signed | Select-Object -Last 3
$size = (Get-Item $signed).Length
if ($size -lt 10000) { throw "the signed apk is only $size bytes" }
Write-Output "the apk is $([math]::Round($size/1MB,1)) MB"
Write-Output "apk: $signed"
Write-Output "package: $package  label: $appName  debug: $Debug"
exit 0
