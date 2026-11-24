param(
    [string]$Abi = 'arm64-v8a',
    [int]$ApiLevel = 28,
    [string]$NdkDir = 'android-ndk-r29'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools\apk'
$source = Join-Path $root 'artifacts\sd-src'
$build = Join-Path $root "artifacts\android-build\$Abi-vulkan"
$tmp = Join-Path $root 'artifacts\tmp'
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

Get-Process -ErrorAction SilentlyContinue |
    Where-Object { $_.ProcessName -match '^(glslc|vulkan-shaders-gen)$' } |
    ForEach-Object {
        Write-Host "killing the leftover $($_.ProcessName) $($_.Id)"
        Stop-Process -Id $_.Id -Force
    }
Start-Sleep -Seconds 2
$env:TEMP = $tmp
$env:TMP = $tmp
$ndk = Join-Path $tools "ndk\$NdkDir"
if (-not (Test-Path $ndk)) {
    $ndk = (Get-ChildItem (Join-Path $tools 'ndk') -Directory | Select-Object -First 1).FullName
}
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
$glslc = Join-Path $ndk 'shader-tools\windows-x86_64\glslc.exe'
if (-not (Test-Path $glslc)) {
    throw "no glslc found under $ndk\shader-tools"
}
$vulkanCmake = Join-Path $tools 'vulkan-cmake'
if (-not (Test-Path (Join-Path $vulkanCmake 'VulkanConfig.cmake'))) {
    throw "the vulkan cmake package is missing at $vulkanCmake, run scripts\prepare-vulkan-toolchain.ps1 first"
}
$genToolchain = Join-Path $tools 'host-toolchain-msvc.cmake'
if (-not (Test-Path $genToolchain)) {
    throw "the shader generator host toolchain is missing at $genToolchain"
}
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) {
    throw "the msvc environment wrapper is missing at $vcvars"
}
if (-not (Test-Path (Join-Path $source 'ggml\CMakeLists.txt'))) {
    throw "the sd.cpp source is missing at $source, clone it with --recursive first"
}

if (Test-Path $build) {
    Remove-Item $build -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $build | Out-Null

$libvulkan = Join-Path $ndk 'toolchains\llvm\prebuilt\windows-x86_64\sysroot\usr\lib\aarch64-linux-android'
$vulkanLib = Get-ChildItem $libvulkan -Recurse -Filter 'libvulkan.so' | Sort-Object FullName | Select-Object -Last 1
if (-not $vulkanLib) {
    throw "no libvulkan.so found in the ndk sysroot at $libvulkan"
}
$spirvInclude = Join-Path $tools 'spirv-headers\include'
if (-not (Test-Path (Join-Path $spirvInclude 'spirv\unified1\spirv.hpp'))) {
    throw "spirv headers are missing at $spirvInclude"
}
$vulkanInclude = "$(Join-Path $tools 'vulkan-headers\include');$spirvInclude"

$arguments = @(
    "-B", "`"$build`"",
    "-S", "`"$source`"",
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=`"$ninja`"",
    "-DCMAKE_TOOLCHAIN_FILE=`"$toolchain`"",
    "-DANDROID_ABI=$Abi",
    "-DANDROID_PLATFORM=android-$ApiLevel",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DGGML_VULKAN=ON",
    "-DGGML_VULKAN_SHADERS_GEN_TOOLCHAIN=`"$genToolchain`"",
    "-DVulkan_GLSLC_EXECUTABLE=`"$glslc`"",
    "-DVulkan_INCLUDE_DIR=`"$vulkanInclude`"",
    "-DVulkan_LIBRARY=`"$($vulkanLib.FullName)`"",
    "-DVulkan_DIR=`"$vulkanCmake`"",
    "-DSPIRV-Headers_DIR=`"$vulkanCmake`"",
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

$line = "call `"$vcvars`" && `"$cmake`" " + ($arguments -join ' ')
cmd /c $line
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }

cmd /c "call `"$vcvars`" && `"$cmake`" --build `"$build`" --target sd-cli matmul-check -j 8"
if ($LASTEXITCODE -ne 0) { throw 'the build failed' }

$binary = Get-ChildItem $build -Recurse -Filter 'sd-cli' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $binary) { throw 'sd-cli was not produced' }
Write-Output "binary: $($binary.FullName) ($([math]::Round($binary.Length/1MB,1)) MB)"
$probe = Get-ChildItem $build -Recurse -Filter 'matmul-check' -File -ErrorAction SilentlyContinue | Select-Object -First 1
if ($probe) {
    Write-Output "probe: $($probe.FullName) ($([math]::Round($probe.Length/1MB,1)) MB)"
} else {
    Write-Output "probe: matmul-check was not produced"
}
exit 0
