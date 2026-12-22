#Requires -Version 7.2
[CmdletBinding()]
param([string]$Compiler='clang++')
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    $out='build/gs'
    [void](New-Item -ItemType Directory -Force $out)
    & $Compiler -std=c++23 -Iinclude -DALMOND_GS_CONSUMER tests/gs/baseline.cpp -o "$out/check.exe"
    if ($LASTEXITCODE) {throw 'GS header consumer compilation failed'}
    $first = & "$out/check.exe"
    if ($LASTEXITCODE) {throw 'GS reference control failed'}
    $second = & "$out/check.exe"
    if ($LASTEXITCODE -or $second -cne $first) {throw 'GS reference replay failed'}
    $second
    & $Compiler -std=c++23 -O2 benchmarks/gs/control.cpp -o "$out/control.exe"
    if ($LASTEXITCODE) {throw 'GS counters compilation failed'}
    & "$out/control.exe"
    if ($LASTEXITCODE) {throw 'GS counter self-test failed'}
} finally {
    Pop-Location
}
