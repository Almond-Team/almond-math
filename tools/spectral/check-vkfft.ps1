#Requires -Version 7.2
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$pin=Get-Content "$PSScriptRoot/vkfft.json" -Raw|ConvertFrom-Json
$src=Get-Content "$PSScriptRoot/sources.json" -Raw|ConvertFrom-Json|ForEach-Object {$_}|Where-Object name -eq VkFFT
$dir="$root/build/spectral/providers/VkFFT"
if(!$env:VULKAN_SDK){throw 'VULKAN_SDK is required for VkFFT comparison'}
if($src.revision -cne $pin.revision -or (Get-FileHash "$root/build/spectral/sources/VkFFT.tar.gz").Hash -cne $src.sha256){throw 'Unexpected VkFFT snapshot'}
foreach($entry in $pin.vkfft){
    if((Get-FileHash "$dir/$($entry.path)").Hash -cne $entry.sha256){throw "Changed VkFFT input $($entry.path)"}
}
foreach($entry in $pin.files){
    if((Get-FileHash "$env:VULKAN_SDK/$($entry.path)").Hash -cne $entry.sha256){throw "Different comparison SDK file $($entry.path). Reference SDK $($pin.sdk)"}
}
$version=& "$env:VULKAN_SDK/Bin/glslang.exe" --version
if($LASTEXITCODE -or $version[0] -notlike "*:$($pin.glslang)"){throw 'Different glslang'}
$compare=Get-Content "$root/build/almond/xmake/profile-release-gpu-compare/xmake.lua" -Raw
$base=Get-Content "$root/build/almond/xmake/profile-release-gpu/xmake.lua" -Raw
foreach($marker in 'ALMOND_TEST_VKFFT','providers/VkFFT','"glslang"','tests/comparison/vkfft.cpp'){
    if(!$compare.Contains($marker) -or $base.Contains($marker)){throw "Incorrect isolation of $marker"}
}
"Verified VkFFT $($pin.revision) and glslang $($pin.glslang). Comparison-only dependencies."
