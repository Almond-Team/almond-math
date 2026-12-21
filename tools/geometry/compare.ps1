param([string]$Case='harmonic')
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    New-Item -ItemType Directory -Force build/geometric | Out-Null
    $manifest = Get-Content 'build/almond/xmake/profile-debug-eigen/conan-graph.json' -Raw
    $eigen = ([regex]::Match($manifest, '"([^"]+?include[\\\\/]+eigen3)"').Value | ConvertFrom-Json)
    if (!$eigen -or !(Test-Path "$eigen/Eigen/Core")) { throw 'Run debug-eigen first' }
    $sources = (Get-ChildItem src/discrete -Filter '*.cpp').FullName
    $extra = @()
    if ($Case -eq 'heat') {
        & ./tools/geometry/central.ps1
        $extra = @('-IREFERENCE/geometry-central/include','-D_USE_MATH_DEFINES','build/geometric/central/central.lib','-Xlinker','/OPT:REF')
    }
    clang++ -std=c++23 -O1 -DNOMINMAX -D_CRT_SECURE_NO_WARNINGS -fuse-ld=lld -Iinclude "-I$eigen" -IREFERENCE/libigl/include "tools/geometry/$Case.cpp" @extra @sources -o "build/geometric/$Case.exe"
    if ($LASTEXITCODE) {throw 'Failed to build comparison'}
    & "./build/geometric/$Case.exe"
    if ($LASTEXITCODE) {throw 'Comparison failed'}
} finally {
    Pop-Location
}
