#Requires -Version 7.2
[CmdletBinding()]
param([string]$Package,[string]$Compiler='clang++',[string]$HardwareReport)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
if (!$Package) { $Package=(& "$PSScriptRoot/build.ps1").Path }
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
$report="$root/build/gpu/viewer-$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssffff'))"
[void][IO.Directory]::CreateDirectory($report)
& $Compiler -std=c++23 -O2 -I "$root/include" -I "$env:VULKAN_SDK/Include" "$root/examples/gs/gpu.cpp" "$root/examples/gs/viewer.cpp" "$PSScriptRoot/splat-viewer.cpp" "$env:VULKAN_SDK/Lib/vulkan-1.lib" -o "$report/viewer.exe"
if ($LASTEXITCODE) {throw 'GS viewer build failed'}
$old=$env:ALMOND_GS_SHADERS
$hashes=[ordered]@{}
try {
    foreach ($kind in 'source','ir') {
        $env:ALMOND_GS_SHADERS=(Resolve-Path "$Package/precise-column/$kind").Path
        $sha=(Get-FileHash "$env:ALMOND_GS_SHADERS/splat_viewer.spv").Hash
        if ($sha -cne $manifest.results["precise-column/$kind/splat_viewer/compute/main"].hashes['client.spv']) {
            throw 'GS viewer hash mismatch'
        }
        $hashes[$kind]=$sha
        & "$report/viewer.exe" "$report/frame-$kind.tsv" > "$report/$kind.tsv"
        if ($LASTEXITCODE) {throw "GS viewer $kind verification failed"}
        $data=Import-Csv -LiteralPath "$report/$kind.tsv" -Delimiter "`t"
        $frames=Import-Csv -LiteralPath "$report/frame-$kind.tsv" -Delimiter "`t"
        if ($data.Count -ne 18 -or $frames.Count -ne 7) { throw 'Incomplete GS viewer run' }
    }
} finally { $env:ALMOND_GS_SHADERS=$old }
$manifestHash=(Get-FileHash "$Package/manifest.json").Hash
if ($HardwareReport) {
    $r=Get-Content $HardwareReport -Raw | ConvertFrom-Json -AsHashtable
    if ($r.result -cne 'hardware' -or $r.manifest -cne $manifestHash -or !$r.coverage.splats.complete) {
        throw 'A qualifying GS hardware report from this build is required'
    }
    $lines=Get-Content -LiteralPath $r.log
    $evidence=& "$PSScriptRoot/check-splats.ps1" -Lines $lines -Programs $r.programs -Package $Package -ManifestHash $manifestHash
    $evidence | ConvertTo-Json -Depth 6 | Set-Content "$report/hardware.json"
}
@{manifest=$manifestHash; programs=$hashes; compiler=(& $Compiler --version | Select-Object -First 1)
  executable=(Get-FileHash "$report/viewer.exe").Hash; precision='precise-column'; cases='fixed analytic grid'
  sources=@(Get-FileHash "$root/examples/gs/gpu.*","$root/examples/gs/viewer.*","$root/examples/gs/ply.hpp","$PSScriptRoot/splat-viewer.cpp" |
            Select-Object @{Name='path';Expression={[IO.Path]::GetRelativePath($root,$_.Path)}},Hash)} | ConvertTo-Json -Depth 6 | Set-Content "$report/metadata.json"
"Verified GS viewer $report"
