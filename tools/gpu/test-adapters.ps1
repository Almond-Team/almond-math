#Requires -Version 7.2
param([Parameter(Mandatory)][string]$Package)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    $out='build/gpu/examples'
    [void][IO.Directory]::CreateDirectory("$PWD/$out")
    $lib='build/almond/xmake/profile-debug-gpu/artifacts/bin/almond-math-spirv.lib'
    $flags=@('/std:c++latest','/EHsc','/MDd','/Iinclude')
    clang-cl @flags "/I$env:VULKAN_SDK/Include" examples/gpu/instancing.cpp "/Fo$out/instancing.obj" "/Fe$out/instancing.exe"
    if ($LASTEXITCODE) {throw 'vulkan build'}
    & "$out/instancing.exe"
    if ($LASTEXITCODE) {throw 'vulkan check'}
    clang-cl @flags examples/gpu/inspect.cpp "/Fo$out/inspect.obj" "/Fe$out/inspect.exe" /link $lib "/LIBPATH:$env:VULKAN_SDK/Lib" SPIRV-Toolsd.lib spirv-cross-cored.lib
    if ($LASTEXITCODE) {throw 'SPIR-V build'}
    & "$out/inspect.exe" "$Package/precise-column/ir/copy.spv"
    if ($LASTEXITCODE) {throw 'SPIR-V check'}
    foreach($exe in 'inspect','instancing') {
        if (llvm-readobj --coff-imports "$out/$exe.exe" | Select-String 'vulkan-1.dll') {throw 'Unexpected loader'}
        if ($LASTEXITCODE) {throw 'Import check'}
    }
    'Offline adapters OK'
} finally { Pop-Location }
