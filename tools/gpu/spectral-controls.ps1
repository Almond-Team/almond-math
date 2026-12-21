#Requires -Version 7.2
[CmdletBinding()]
param([ValidateSet('debug-gpu','release-gpu','release-gpu-compare')][string]$Profile='release-gpu',
      [ValidatePattern('^[0-9a-f]{32}$')][string]$Uuid)
$ErrorActionPreference = 'Stop'
if (!$env:SLANG_ROOT -or !$env:VULKAN_SDK) { throw 'Set SLANG_ROOT and VULKAN_SDK for the spectral GPU controls' }
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/$Profile").FullName
$tools = & "$PSScriptRoot/check.ps1"
$header = Get-Content -LiteralPath "$($tools.Sdk)/Include/vulkan/vulkan_core.h"
$version = $header | Select-String '^#define VK_HEADER_VERSION\s+(\d+)' | Select-Object -First 1
if (!$version) { throw 'Missing Vulkan SDK header version' }
$build = & "$PSScriptRoot/build.ps1"
$manifest = Get-Content -LiteralPath "$($build.Path)/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
$programs = foreach ($kind in 'source','ir') {
    foreach ($group in 32,64) {
        $name = if ($group -eq 32) { 'copy32' } else { 'copy' }
        $key = "precise-column/$kind/$name"
        $record = $manifest.results["$key/compute/main"]
        $module = "$($build.Path)/$key.spv"
        $reflection = Join-Path (Split-Path "$root/build/gpu/$($record.artifact)" -Parent) 'reflection.json'
        if ((Get-FileHash $module).Hash -cne $record.hashes['client.spv'] -or
            (Get-FileHash $reflection).Hash -cne $record.hashes['reflection.json']) { throw "Stale $key" }
        & $tools.Validator --target-env vulkan1.2 $module
        if ($LASTEXITCODE) {throw "Invalid $key"}
        $info = Get-Content -LiteralPath $reflection -Raw | ConvertFrom-Json
        $entry = $info.entryPoints[0]
        if ($info.entryPoints.Count -ne 1 -or $entry.name -cne 'main' -or ($entry.threadGroupSize -join ',') -ne "$group,1,1" -or
            $info.parameters.Count -ne 3 -or $info.parameters[0].binding.index -ne 0 -or $info.parameters[1].binding.index -ne 1 -or
            $info.parameters[2].binding.kind -cne 'pushConstantBuffer') { throw "Wrong reflection for $key" }
        [ordered]@{ shader="$key.spv"; group=$group; hashes=$record.hashes }
    }
}
$exe = "$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-gpu-tests.exe"
$flags = if ($Uuid) { "--uuid=$Uuid" }
$flags = @($flags | Where-Object { $_ })
& $exe $build.Path @flags > "$dir/device.tsv" 2> "$dir/device.stderr"
$rc = $LASTEXITCODE
$lines = Get-Content "$dir/device.tsv"
$reason = Get-Content "$dir/device.stderr" -Raw
$device = @($lines -match '^device\s')
$status = 'failed'
if ($rc -ne 0 -and !$device.Count -and $reason -match 'no eligible physical Vulkan 1.2 compute device') {
    $status='unavailable'
} elseif (!$rc -and $device.Count -eq 1 -and $lines[-1] -ceq "completed`thardware" -and !($lines -match '\s+fail$')) {
    foreach ($program in $programs) {
        foreach ($n in 0,1,31,32,33,63,64,65,257) {
            $op = if ($n) {'dispatch'} else {'empty'}
            if ("$op`t$($program.shader)`t$n`t$($program.group)" -cnotin $lines) {throw "Missing $op for $n"}
        }
    }
    $status='hardware'
}
$evidence = [ordered]@{
    result=$status; exitCode=$rc; profile=$Profile; compiler=$tools.SlangVersion; sdk=$tools.Sdk
    headerVersion=$version.Matches[0].Groups[1].Value; validator=$tools.ValidatorVersion
    programs=$programs; executable=(Get-FileHash $exe).Hash; device=$device; diagnostics=$reason
    copyChecks=@($lines -match '^case\s+copy\s').Count
}
if ($status -eq 'hardware' -and !$evidence.copyChecks) { throw 'No copy checks' }
$evidence | ConvertTo-Json -Depth 7 | Set-Content "$dir/$status.json"
if ($status -ne 'hardware') { throw "$status $reason" }
[pscustomobject]$evidence | Select-Object result,compiler,headerVersion,copyChecks
