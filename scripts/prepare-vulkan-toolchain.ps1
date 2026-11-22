param(
    [string]$NdkVersion = 'r29'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$tools = Join-Path $root 'tools\apk'
$cmake = Join-Path $tools 'cmake-3.22.1-windows-x86_64\bin\cmake.exe'
if (-not (Test-Path $cmake)) {
    $cmake = (Get-Command cmake -ErrorAction Stop).Source
}

$ndk = Join-Path $tools "ndk\android-ndk-$NdkVersion"
if (-not (Test-Path $ndk)) {
    throw "the ndk $NdkVersion is missing, unpack it into $tools\ndk first"
}
$glslc = Join-Path $ndk 'shader-tools\windows-x86_64\glslc.exe'
if (-not (Test-Path $glslc)) {
    throw "the ndk has no glslc at $glslc"
}

$ninja = Join-Path $tools 'ninja\ninja.exe'
if (-not (Test-Path $ninja)) {
    throw 'the ninja build tool is missing, put it in tools\apk\ninja'
}

$headers = Join-Path $tools 'vulkan-headers'
$spirv = Join-Path $tools 'spirv-headers'
foreach ($pair in @(@($headers, 'vulkan-headers'), @($spirv, 'spirv-headers'))) {
    $source = $pair[0]
    if (-not (Test-Path (Join-Path $source 'include'))) {
        throw "the headers are missing at $source"
    }
}

$install = Join-Path $tools 'vulkan-cmake'
if (Test-Path $install) {
    Remove-Item $install -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $install | Out-Null

foreach ($source in @($headers, $spirv)) {
    $work = Join-Path $tools ('cmake-build-' + (Split-Path -Leaf $source))
    if (Test-Path $work) {
        Remove-Item $work -Recurse -Force
    }
    & $cmake -S $source -B $work -G Ninja -DCMAKE_MAKE_PROGRAM=$ninja -DCMAKE_INSTALL_PREFIX=$install | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "the cmake configure of $source failed" }
    & $cmake --install $work | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "the cmake install of $source failed" }
    Remove-Item $work -Recurse -Force
}

$vulkanConfig = Join-Path $install 'share\cmake\VulkanConfig.cmake'
if (-not (Test-Path $vulkanConfig)) {
    $vulkanConfig = (Get-ChildItem $install -Recurse -Filter 'VulkanConfig.cmake' | Select-Object -First 1).FullName
}
if (-not $vulkanConfig) { throw 'the vulkan cmake config was not installed' }

$text = Get-Content $vulkanConfig -Raw
if ($text -notmatch 'glslc') {
    $addition = @"

if(NOT TARGET Vulkan::glslc)
    add_executable(Vulkan::glslc IMPORTED)
    set_target_properties(Vulkan::glslc PROPERTIES IMPORTED_LOCATION "$glslc")
endif()
"@
    Add-Content -Path $vulkanConfig -Value $addition
    Write-Output "the glslc component was added to the vulkan cmake config"
}

$spirvConfig = (Get-ChildItem $install -Recurse -Filter 'SPIRV-HeadersConfig.cmake' | Select-Object -First 1).FullName
if (-not $spirvConfig) { throw 'the spirv headers cmake config was not installed' }

Write-Output "glslc: $glslc"
Write-Output "vulkan config: $vulkanConfig"
Write-Output "spirv config: $spirvConfig"
exit 0
