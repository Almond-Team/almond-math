#Requires -Version 7.2
[CmdletBinding()]
param([ValidateRange(1,64)][int]$Jobs=2, [switch]$CpuOnly)
$ErrorActionPreference='Stop'
$targets=[ordered]@{
    'release' = 'almond-math-domain-tests','almond-math-ga-consumers','almond-math-graphics-example','almond-math-numerical-tests'
    'release-fractals' = 'almond-math-fractal-headers','almond-math-fractal-linked','almond-math-fractal-frames'
}
if (!$CpuOnly) {
    $targets['release-fractal-examples']='almond-math-fractal-zoom','explorer','formula_playground','multidimensional','flame_studio'
    $targets['release-gpu']='almond-math-gpu-tests'
    $targets['release-benchmarks']='almond-math-google-benchmarks','almond-math-catch2-benchmarks'
}
$oldConfig=$env:XMAKE_CONFIGDIR
$oldGlobal=$env:XMAKE_GLOBALDIR
Push-Location "$PSScriptRoot/../.."
try {
    foreach ($name in $targets.Keys) {
        $env:XMAKE_CONFIGDIR=$oldConfig
        $env:XMAKE_GLOBALDIR=$oldGlobal
        $log=almond project generate --profile $name --offline
        if ($LASTEXITCODE) { $log; throw "Generate $name" }
        $stage=(Resolve-Path "build/almond/xmake/profile-$name").Path
        $env:XMAKE_CONFIGDIR=Join-Path $stage 'xmake-config'
        $env:XMAKE_GLOBALDIR=(Resolve-Path build/xmake-global).Path
        Push-Location $stage
        try {
            foreach ($target in $targets[$name]) {
                xmake build -P $stage -y -j $Jobs $target
                if ($LASTEXITCODE) { throw "Build $name $target" }
                "Built $name $target"
            }
        } finally {Pop-Location}
    }
} finally {
    $env:XMAKE_CONFIGDIR=$oldConfig
    $env:XMAKE_GLOBALDIR=$oldGlobal
    Pop-Location
}
