param(
    [string]$Abi = 'arm64-v8a',
    [int]$ApiLevel = 26
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools\apk'
$source = Join-Path $root 'artifacts\sd-src'
$build = Join-Path $root "artifacts\android-build\$Abi"
$ndk = (Get-ChildItem (Join-Path $tools 'ndk') -Directory | Select-Object -First 1).FullName
$toolchain = Join-Path $ndk 'build\cmake\android.toolchain.cmake'
$cmake = Join-Path $tools 'cmake-3.22.1-windows-x86_64\bin\cmake.exe'
if (-not (Test-Path $cmake)) {
    $cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
}
if (-not $cmake) {
    throw 'no cmake found, put one in tools\apk\cmake-3.22.1-windows-x86_64'
}
$ninja = Join-Path $tools 'ninja\ninja.exe'
if (-not (Test-Path $ninja)) {
    throw 'no ninja found, put one in tools\apk\ninja'
}

if (-not (Test-Path (Join-Path $source 'ggml\CMakeLists.txt'))) {
    throw "the sd.cpp source is missing at $source, clone it with --recursive first"
}

if (Test-Path $build) {
    Remove-Item $build -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $build | Out-Null

$arguments = @(
    "-B", $build,
    "-S", $source,
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_TOOLCHAIN_FILE=$toolchain",
    "-DANDROID_ABI=$Abi",
    "-DANDROID_PLATFORM=android-$ApiLevel",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DGGML_VULKAN=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_OPENMP=OFF",
    "-DGGML_LLAMAFILE=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_METAL=OFF",
    "-DGGML_WEBGPU=OFF",
    "-DGGML_SYCL=OFF",
    "-DGGML_BLAS=OFF",
    "-DGGML_RPC=OFF",
    "-DGGML_BUILD_TESTS=OFF",
    "-DGGML_BUILD_EXAMPLES=ON",
    "-DGGML_BUILD_SERVER=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_BUILD_COMMON=ON"
)

cmake @arguments
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }

cmake --build $build --target sd-cli -j 8
if ($LASTEXITCODE -ne 0) { throw 'the build failed' }

$binary = Get-ChildItem $build -Recurse -Filter 'sd-cli' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $binary) { throw 'sd-cli was not produced' }
Write-Output "binary: $($binary.FullName) ($([math]::Round($binary.Length/1MB,1)) MB)"
exit 0
