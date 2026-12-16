#Requires -Version 7.2
[CmdletBinding()]
param([string]$Package)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
if (!$Package) { $Package=(& "$PSScriptRoot/build.ps1").Path }
$plan=Import-PowerShellDataFile "$PSScriptRoot/shaders.psd1"
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
if ($manifest.api -ne $plan.Api) {throw 'API version mismatch'}
$dist="$root/build/gpu/dist/$([guid]::NewGuid().ToString('N'))"
foreach ($kind in 'source','ir') {
    $base=if($kind -eq 'source'){"$Package/source"}else{"$Package/precise-column/ir"}
    $suffix=if($kind -eq 'source'){'.slang'}else{'.slang-module'}
    $entries=[ordered]@{}
    foreach ($m in $plan.Modules) {
        $path="almond/math/$m$suffix"
        $record=$manifest.results["precise-column/modules/$m"]
        $source="source/almond/math/$m.slang"
        $hash=if ($kind -eq 'source') {$record.spec.inputs[$source]} else {$record.hashes['library.slang-module']}
        if (!$hash -or $hash -ne (Get-FileHash "$base/$path").Hash) {throw "$kind mismatch $m"}
        $deps=@()
        foreach ($dependency in $record.spec.graph.Keys) {
            $input="precise-column/ir/almond/math/$dependency.slang-module"
            if (!$entries[$dependency] -or $entries[$dependency].source -ne $record.spec.graph[$dependency][$dependency] -or
                $record.spec.inputs[$input] -ne $manifest.results["precise-column/modules/$dependency"].hashes['library.slang-module']) {
                throw "Inconsistent dependency $m -> $dependency"
            }
            $deps+=$dependency
        }
        $entries[$m]=[ordered]@{ path=$path; sha256=$hash; source=$record.spec.inputs[$source]; dependencies=$deps; name="almond/math/$m" }
        [void][IO.Directory]::CreateDirectory((Split-Path "$dist/$kind/$path"))
        [IO.File]::Copy("$base/$path","$dist/$kind/$path")
    }
    $description=[ordered]@{ api=$plan.Api; schema=1; kind=$kind; toolchain=$manifest.toolchain; modules=$entries
        options=@('-matrix-layout-column-major','-fp-mode','precise','-profile','spirv_1_5','-target','spirv','-emit-spirv-directly') }
    $description | ConvertTo-Json -Depth 20 | Set-Content "$dist/$kind/manifest.json"
}
$dist
