#Requires -Version 7.2
[CmdletBinding()]
param(
    [string]$Slangc,
    [string]$Sdk = $env:VULKAN_SDK,
    [switch]$UseUserEnvironment,
    [switch]$AllowDifferentVersion
)
$ErrorActionPreference = 'Stop'

function Resolve-GpuFile([string]$File, [string]$Reason) {
    if (!(Test-Path -LiteralPath $File -PathType Leaf)) { throw "$Reason requires $File" }
    (Get-Item -LiteralPath $File).FullName
}

$root = $env:SLANG_ROOT
if ($UseUserEnvironment) {
    $root = [Environment]::GetEnvironmentVariable('SLANG_ROOT','User')
    if (!$root) { throw 'User SLANG_ROOT is empty' }
}
if ($Slangc) {
    $compiler = Resolve-GpuFile $Slangc '-Slangc'
} elseif ($root) {
    $compiler = Resolve-GpuFile (Join-Path $root 'bin/slangc.exe') 'SLANG_ROOT'
} else {
    $compiler = (Get-Command slangc.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    if (!$compiler) { throw 'Cannot find slangc.exe. Set SLANG_ROOT, PATH or -Slangc.' }
}
$version = (& $compiler -version 2>&1 | Out-String).Trim()
if ($LASTEXITCODE -or !$version) { throw "Cannot query $compiler" }
if (!$AllowDifferentVersion -and $version -ne '2026.24.1') { throw "Expected Slang 2026.24.1, found $version ($compiler)" }
if (!$Sdk -or ![IO.Path]::IsPathFullyQualified($Sdk)) { throw 'GPU profiles require an absolute VULKAN_SDK' }
$required = @('Include/vulkan/vulkan_core.h','Include/spirv_cross/spirv_cross.hpp','Include/spirv-tools/libspirv.h',
    'Lib/vulkan-1.lib','Lib/spirv-cross-core.lib','Lib/spirv-cross-cored.lib','Lib/SPIRV-Tools.lib','Lib/SPIRV-Toolsd.lib')
foreach ($item in $required) { $null = Resolve-GpuFile (Join-Path $Sdk $item) 'VULKAN_SDK' }
$validator = Resolve-GpuFile (Join-Path $Sdk 'Bin/spirv-val.exe') 'VULKAN_SDK'
$valVersion = (& $validator --version | Select-Object -First 1)
if ($LASTEXITCODE) { throw "Cannot query $validator" }
[pscustomobject]@{
    Slangc = $compiler
    SlangVersion = $version
    Pinned = $version -eq '2026.24.1'
    Sdk = $Sdk
    Validator = $validator
    ValidatorVersion = $valVersion
}
