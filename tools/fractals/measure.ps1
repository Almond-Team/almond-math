#Requires -Version 7.2
param([string]$Root = "$PSScriptRoot/../..")
$ErrorActionPreference = 'Stop'
Push-Location $Root
try {
    $bin = 'build/almond/xmake/profile-release-benchmarks/artifacts/bin'
    & "$bin/almond-math-google-benchmarks.exe" '--benchmark_filter=^(paired|orbit_graph|orbit_control|orbit_batch|formula_cost)/' --benchmark_min_time=0.03s --benchmark_repetitions=5 --benchmark_out=build/fractal-cpu.json --benchmark_out_format=json > build/fractal-google.log
    if ($LASTEXITCODE) {throw 'Google Benchmark failure'}
    foreach ($r in 0..4) {
        & "$bin/almond-math-catch2-benchmarks.exe" '[fractal-paired]' --rng-seed 47 --benchmark-samples 20 --benchmark-resamples 1000 --benchmark-warmup-time 5 --reporter XML --out "build/fractal-catch-$r.xml"
        if ($LASTEXITCODE) {throw "Catch2 Benchmark failure $r"}
    }
    & "$PSScriptRoot/allocations.ps1"
} finally {Pop-Location}
