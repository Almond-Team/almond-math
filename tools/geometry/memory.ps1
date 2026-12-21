param([ValidateSet("memory","convergence")][string]$Case="memory")
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    New-Item -ItemType Directory -Force build/geometric | Out-Null
    $sources = (Get-ChildItem src/discrete -Filter '*.cpp').FullName
    clang++ -std=c++23 -O2 -fuse-ld=lld -Iinclude "tools/geometry/$Case.cpp" @sources -o "build/geometric/$Case.exe"
    if ($LASTEXITCODE) { throw 'Failed to build geometry probe' }
    & "./build/geometric/$Case.exe"
    if ($LASTEXITCODE) { throw 'Geometry probe failed' }
} finally {
    Pop-Location
}
