#Requires -Version 7.2
[CmdletBinding()]
param([ValidateRange(1,32)][int]$Jobs=3,[switch]$DebugBuild)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$work=Join-Path $root ('build/gs/cpu-'+[guid]::NewGuid().ToString('N').Substring(0,8))
[void][IO.Directory]::CreateDirectory($work)
Write-Host "Clean CPU tree $work"
foreach($item in 'almond.lua','conan.lock','include','src','bindings','benchmarks','shaders','examples','tests','third_party','tools/gs') {
    $target=Split-Path "$work/$item"
    [void][IO.Directory]::CreateDirectory($target)
    Copy-Item -LiteralPath "$root/$item" -Destination $target -Recurse
}
Push-Location $work
try {
    & ./tools/gs/check.ps1
    $profile=if($DebugBuild){'debug'}else{'release'}
    & almond project generate --profile $profile --offline --format json > generate.json
    if($LASTEXITCODE){throw "Generation failed in $work"}
    $stage=(Resolve-Path "build/almond/xmake/profile-$profile").Path
    $config=$env:XMAKE_CONFIGDIR
    $globalDir=$env:XMAKE_GLOBALDIR
    Push-Location $stage
    try {
        $env:XMAKE_CONFIGDIR=Join-Path $stage 'xmake-config'
        $env:XMAKE_GLOBALDIR=Join-Path $work 'build/xmake-global'
        xmake build -P $stage -y -j $Jobs almond-math-domain-tests > "$work/compile.log"
        if ($LASTEXITCODE) {throw "Compilation failed in $work"}
    } finally {
        $env:XMAKE_CONFIGDIR=$config
        $env:XMAKE_GLOBALDIR=$globalDir
        Pop-Location
    }
    & "$stage/artifacts/bin/almond-math-domain-tests.exe"
    if($LASTEXITCODE){throw "Domain tests failed in $work"}
    Write-Host "Passed $profile domain suite"
} finally {Pop-Location}
