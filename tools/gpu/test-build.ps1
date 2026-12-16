#Requires -Version 7.2
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$work = "$root/build/gpu/test $([guid]::NewGuid())"
$plan = Import-PowerShellDataFile "$PSScriptRoot/shaders.psd1"
foreach ($path in (@($plan.Programs.File) + @($plan.Modules | ForEach-Object {"shaders/slang/almond/math/$_.slang"}))) {
    [void][IO.Directory]::CreateDirectory((Split-Path "$work/$path"))
    [IO.File]::Copy("$root/$path","$work/$path",$true)
}
function Build-TestCopy { & "$PSScriptRoot/build.ps1" -Root $work -Out "$work/out" }
$a = Build-TestCopy
$b = Build-TestCopy
if (!$a.Compiled -or $b.Compiled -or $b.Hits -ne $a.Compiled) { throw 'Offline cache miss' }
$path = "$work/shaders/slang/almond/math/types.slang"
Add-Content -LiteralPath $path -Value 'namespace almond { public struct RevisionTest { public int value; }; }'
$c = Build-TestCopy
$first = (Get-Content "$($a.Path)/manifest.json" -Raw | ConvertFrom-Json -AsHashtable).results
$last = (Get-Content "$($c.Path)/manifest.json" -Raw | ConvertFrom-Json -AsHashtable).results
foreach ($id in $first.Keys) {
    foreach ($file in $first[$id].spec.inputs.Keys) {
        if ($file -match 'almond/math/(.+)\.slang-module$') {
            $module = $Matches[1]
            if (!$first[$id].spec.graph[$module][$module]) { throw "Missing dependency graph for $id -> $module" }
        }
    }
    $dependent = $first[$id].spec.inputs.Keys -match '/types\.slang'
    if ([bool]$dependent -eq ($first[$id].key -eq $last[$id].key)) { throw "Dependency error $id" }
}
$check = & "$PSScriptRoot/check.ps1"
foreach ($kind in 'source','ir') {
    $isolated = "$work/$kind"
    $base = if ($kind -eq 'source') {"$($c.Path)/source"} else {"$($c.Path)/precise-column/ir"}
    [void][IO.Directory]::CreateDirectory($isolated)
    Copy-Item "$base/almond" $isolated -Recurse
    Copy-Item "$work/tests/gpu/shaders/copy.slang" "$isolated/client.slang"
    Push-Location $isolated
    try {
        foreach ($size in 32,64) {
            & $check.Slangc client.slang -I . -stage compute -entry main "-DGROUP_SIZE=$size" -target spirv -profile spirv_1_5 -emit-spirv-directly -fp-mode precise -matrix-layout-column-major -depfile client.d -o "client$size.spv"
            if ($LASTEXITCODE) {throw "$kind $size"}
            & $check.Validator --target-env vulkan1.2 "client$size.spv"
            if ($LASTEXITCODE) {throw "$kind $size validation"}
            $ir = (Get-Content client.d -Raw).Contains('types.slang-module')
            if ($ir -ne ($kind -eq 'ir')) { throw 'Wrong import source' }
        }
    } finally { Pop-Location }
}
$current = "$work/out/current.json"
$hash = (Get-FileHash $current).Hash
Add-Content "$work/tests/gpu/shaders/copy.slang" -Value 'broken syntax'
try { Build-TestCopy; throw 'Unexpected success' }
catch { if ("$_" -notmatch 'precise-column/source/copy32/compute/main') { throw } }
if ($hash -ne (Get-FileHash $current).Hash) { throw 'Published after failure' }
"Build, cache, invalidation, isolated specialization and failed publication passed in $work"
