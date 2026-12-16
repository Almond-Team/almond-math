#Requires -Version 7.2
param([string]$Slangc)
$ErrorActionPreference = 'Stop'
$check = Join-Path $PSScriptRoot 'check.ps1'
$tools = & $check -Slangc $Slangc
$oldPath = $env:PATH
$oldRoot = $env:SLANG_ROOT
$dir = Join-Path ([IO.Path]::GetTempPath()) "almond math $([guid]::NewGuid())"
$bin = Join-Path $dir 'bin'
function Assert-GpuFailure([scriptblock]$Action, [string]$Expected) {
    try { & $Action } catch { if ($_.Exception.Message.Contains($Expected)) { return }; throw }
    throw "Expected diagnostic for $Expected"
}
try {
    New-Item -ItemType Directory -Path $bin | Out-Null
    $source = Split-Path $tools.Slangc
    Copy-Item -LiteralPath $tools.Slangc -Destination $bin
    $env:PATH = "$source;$oldPath"
    $env:SLANG_ROOT = $dir
    $copy = Join-Path $bin 'slangc.exe'
    if ((& $check -Slangc $tools.Slangc).Slangc -ne $tools.Slangc) { throw 'Explicit path lost priority' }
    if ((& $check).Slangc -ne $copy) { throw 'Root with spaces lost priority' }
    Assert-GpuFailure { & $check -Slangc "$dir/missing.exe" } '-Slangc'
    $env:SLANG_ROOT = $null
    if ((& $check).Slangc -ne $tools.Slangc) { throw 'PATH resolution failed' }
    Assert-GpuFailure { & $check -Sdk $dir } 'VULKAN_SDK'
    $env:PATH = ''
    Assert-GpuFailure { & $check } 'Cannot find slangc.exe'
    'GPU tool discovery OK'
} finally {
    $env:PATH = $oldPath
    $env:SLANG_ROOT = $oldRoot
    if ((Split-Path $dir) -eq [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetTempPath()) -and (Split-Path $dir -Leaf) -like 'almond math *') {
        Remove-Item -LiteralPath $dir -Recurse -Force
    }
}
