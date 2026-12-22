#Requires -Version 7.2
param([string]$Root = "$PSScriptRoot/../..")
$ErrorActionPreference = 'Stop'
Push-Location $Root
try {
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vs = & "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        & "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    }
    $graph = 'build/almond/xmake/profile-release-benchmarks/artifacts/bin/almond-math-graph.lib'
    cl /nologo /O2 /DNDEBUG /MD /std:c++latest /permissive- /EHsc /utf-8 /Iinclude benchmarks/fractals/allocations.cpp $graph /Fobuild/fractal-allocations.obj /Febuild/fractal-allocations.exe
    if ($LASTEXITCODE) {throw 'allocation diagnostic build'}
    & ./build/fractal-allocations.exe > build/fractal-allocations.csv
    if ($LASTEXITCODE) {throw 'allocation diagnostic failed'}
    Get-Content build/fractal-allocations.csv
} finally {Pop-Location}
