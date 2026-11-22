param(
    [string]$Abi = 'arm64-v8a',
    [int]$ApiLevel = 28
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools\apk'
$source = Join-Path $root 'artifacts\sd-src'
$build = Join-Path $root "artifacts\android-build\$Abi-opencl"
$ndk = (Get-ChildItem (Join-Path $tools 'ndk') -Directory | Where-Object { $_.Name -like '*r29*' } | Select-Object -First 1).FullName
$toolchain = Join-Path $ndk 'build\cmake\android.toolchain.cmake'
$cmake = Join-Path $tools 'cmake-3.22.1-windows-x86_64\bin\cmake.exe'
$ninja = Join-Path $tools 'ninja\ninja.exe'
$headers = Join-Path $tools 'opencl-headers'
$loader = Join-Path $tools 'libOpenCL.so'

if (-not (Test-Path (Join-Path $source 'ggml\CMakeLists.txt'))) {
    throw "the sd.cpp source is missing at $source, clone it with --recursive first"
}
if (-not (Test-Path $headers)) {
    throw "the opencl headers are missing, run scripts\prepare-vulkan-toolchain.ps1 first"
}
if (-not (Test-Path $loader)) {
    throw "the opencl loader is missing, pull it from the device with adb pull /vendor/lib64/libOpenCL.so"
}

$sysroot = Join-Path $ndk 'toolchains\llvm\prebuilt\windows-x86_64\sysroot'
Copy-Item -Path (Join-Path $headers 'CL') -Destination (Join-Path $sysroot 'usr\include') -Recurse -Force
$triple = if ($Abi -eq 'arm64-v8a') { 'aarch64-linux-android' } else { 'armv7a-linux-androideabi' }
$libDir = Join-Path $sysroot "usr\lib\$triple"
New-Item -ItemType Directory -Force -Path $libDir | Out-Null
Copy-Item -Path $loader -Destination (Join-Path $libDir 'libOpenCL.so') -Force
Write-Output "the opencl headers and the loader are in the ndk sysroot"

if (Test-Path $build) {
    Remove-Item $build -Recurse -Force
}

$arguments = @(
    '-B', $build,
    '-S', $source,
    '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
    "-DANDROID_ABI=$Abi",
    "-DANDROID_PLATFORM=android-$ApiLevel",
    '-DCMAKE_BUILD_TYPE=Release',
    '-DSD_OPENCL=ON',
    '-DGGML_OPENCL=ON',
    '-DCMAKE_CXX_FLAGS=-DGGML_USE_OPENCL',
    '-DGGML_NATIVE=OFF',
    '-DGGML_OPENMP=OFF',
    '-DGGML_VULKAN=OFF',
    '-DGGML_LLAMAFILE=OFF',
    '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_SERVER=OFF',
    '-DLLAMA_CURL=OFF',
    '-DGGML_BUILD_EXAMPLES=ON'
)

& $cmake @arguments
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }

& $cmake --build $build --target sd-cli -j 8
if ($LASTEXITCODE -ne 0) { throw 'the build failed' }

$binary = Get-ChildItem $build -Recurse -Filter 'sd-cli' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $binary) { throw 'sd-cli was not produced' }
$strip = Join-Path $ndk 'toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe'
& $strip $binary.FullName
Copy-Item $binary.FullName (Join-Path $root "artifacts\android-build\sd-cli-arm64-opencl") -Force
Write-Output "binary: $($binary.FullName) ($([math]::Round($binary.Length/1MB,1)) MB)"
exit 0
