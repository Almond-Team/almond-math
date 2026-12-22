#Requires -Version 7.2
[CmdletBinding()]
param([string]$Root = "$PSScriptRoot/../..")
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path $Root).Path
$scratch = Join-Path $root "build/consumer-$([guid]::NewGuid().ToString('N'))"
[void](New-Item -ItemType Directory -Path $scratch)
$bin = "$root/build/almond/xmake"
$lib = "$bin/profile-release-fractals/artifacts/bin"
Copy-Item -LiteralPath "$root/include" -Destination $scratch -Recurse
foreach ($component in 'graph','batch') {
    Copy-Item -LiteralPath "$lib/almond-math-$component.lib" -Destination $scratch
}
foreach ($case in 'headers','linked') {
    Copy-Item -LiteralPath "$root/tests/fractals/$case.cpp" -Destination $scratch
}
Copy-Item -LiteralPath "$root/examples/fractals/frames.cpp" -Destination $scratch
@'
cmake_minimum_required(VERSION 3.24)
project(fractal_consumer LANGUAGES CXX)
enable_testing()
foreach(client IN ITEMS headers linked frames)
    add_executable(${client} ${client}.cpp)
    target_compile_features(${client} PRIVATE cxx_std_23)
    target_include_directories(${client} PRIVATE include)
    target_compile_options(${client} PRIVATE /utf-8 /permissive-)
    add_test(NAME ${client} COMMAND ${client})
endforeach()
target_link_libraries(linked PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/almond-math-graph.lib" "${CMAKE_CURRENT_SOURCE_DIR}/almond-math-batch.lib")
target_link_libraries(frames PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/almond-math-graph.lib")
'@ | Set-Content "$scratch/CMakeLists.txt"
Push-Location $scratch
$oldVulkan=$env:VULKAN_SDK
$oldSlang=$env:SLANG_ROOT
try {
    $env:VULKAN_SDK=$null
    $env:SLANG_ROOT=$null
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vs = & "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        & "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
    cmake -S . -B standalone -G 'NMake Makefiles' -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) {throw 'consumer configure'}
    cmake --build standalone --config Release
    if ($LASTEXITCODE) {throw 'consumer build'}
    ctest --test-dir standalone -C Release --output-on-failure
    if ($LASTEXITCODE) {throw 'consumer tests'}
    foreach ($case in 'domain-tests','ga-consumers','graphics-example','numerical-tests') {
        & "$bin/profile-release/artifacts/bin/almond-math-$case.exe"
        if ($LASTEXITCODE) {throw $case}
        "passed $case"
    }
    & "$bin/profile-release-fractal-examples/artifacts/bin/almond-math-fractal-zoom.exe"
    if ($LASTEXITCODE) {throw 'zoom'}
    "Consumer directory $scratch"
} finally {
    $env:VULKAN_SDK=$oldVulkan
    $env:SLANG_ROOT=$oldSlang
    Pop-Location
}
