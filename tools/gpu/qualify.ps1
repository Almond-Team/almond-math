#Requires -Version 7.2
[CmdletBinding()]
param([string]$Almond='almond',[string]$Uuid,[switch]$Validation,[switch]$SdkLayersOnly,
      [ValidateRange(1,64)][int]$Jobs)
$ErrorActionPreference='Stop'
if ($SdkLayersOnly -and !$Validation) {throw 'Use -SdkLayersOnly with -Validation'}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$work="$root/build/gpu/clean-$([guid]::NewGuid().ToString('N').Substring(0,8))"
[void][IO.Directory]::CreateDirectory($work)
Write-Host "Qualification workspace $work"
foreach($item in 'almond.lua','conan.lock','include','src','bindings','benchmarks','shaders','examples','tests','tools/gpu') {
    $target=Split-Path "$work/$item"
    [void][IO.Directory]::CreateDirectory($target)
    Copy-Item -LiteralPath "$root/$item" -Destination $target -Recurse
}
Push-Location $work
try {
    [void][IO.Directory]::CreateDirectory("$work/build/gpu/reports")
    foreach ($pass in 'cold','warm') {
        $build=& ./tools/gpu/build.ps1
        Write-Host "$pass compiled=$($build.Compiled) hits=$($build.Hits)"
        if (($pass -eq 'warm' -and $build.Compiled) -or ($pass -eq 'cold' -and $build.Hits)) {throw 'Cache check failed'}
        foreach ($profile in 'debug-gpu','release-gpu') {
            $log="build/gpu/reports/$pass-$profile.json"
            if ($Jobs) {
                & $Almond project generate --profile $profile --offline --format json > $log
                if ($LASTEXITCODE) {throw "Almond generation failed. See $work/$log"}
                $stage=(Resolve-Path "build/almond/xmake/profile-$profile").Path
                $config=$env:XMAKE_CONFIGDIR
                $globalDir=$env:XMAKE_GLOBALDIR
                Push-Location $stage
                try {
                    $env:XMAKE_CONFIGDIR=Join-Path $stage 'xmake-config'
                    $env:XMAKE_GLOBALDIR=Join-Path $work 'build/xmake-global'
                    xmake build -P $stage -y -j $Jobs almond-math-gpu-tests > "$work/$log.build"
                } finally {
                    $env:XMAKE_CONFIGDIR=$config
                    $env:XMAKE_GLOBALDIR=$globalDir
                    Pop-Location
                }
            } else {
                & $Almond build project --target almond-math-gpu-tests --profile $profile --offline --format json > $log
            }
            if ($LASTEXITCODE) {throw "Almond Build failed. See $work/$log"}
            & ./tools/gpu/test.ps1 -Package $build.Path -Profile $profile -Uuid $Uuid
            $latest=Get-ChildItem "build/gpu/reports/$profile-*.json" | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
            $evidence=Get-Content -Raw -LiteralPath $latest.FullName | ConvertFrom-Json
            if (!$evidence.coverage.splats.complete -or $evidence.splats.passes -ne 64) {
                throw "Incomplete GS qualification $profile"
            }
            if ($evidence.result -ne 'hardware' -or !$evidence.coverage.foundations.complete -or
                $evidence.foundations.requests -ne 36 -or $evidence.foundations.inputs -ne 660) {
                throw "Incomplete numerical qualification $profile"
            }
        }
    }
    if ($Validation) { & ./tools/gpu/test.ps1 -Package $build.Path -Profile debug-gpu -Uuid $Uuid -Validation -SdkLayersOnly:$SdkLayersOnly }
    Write-Host "Verified reports in $work/build/gpu/reports"
} finally { Pop-Location }
