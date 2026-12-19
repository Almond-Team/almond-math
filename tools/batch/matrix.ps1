#Requires -Version 7.2
[CmdletBinding()]
param([ValidateRange(0,62)][int]$Processor=0,[switch]$ListOnly)
$ErrorActionPreference='Stop'
# Explicit x64 qualification set. Missing ISA variants must fail the full experiment.
function Get-QualificationCases {
    $paths='cpp','sse2','avx2','highway','hwy128','hwy256','xsimd','xsimd128','xsimd256'
    foreach ($n in 257,65536) {
        foreach ($stage in 'original','count','snapshot','reads','cpp','restrict') {"lab/stages/f32/strict/soa/$stage/$n/real_time"}
        "lab/mask/f32/bits/prepare/cpp/$n/real_time"
        "lab/scene/f32/strict/aos/cpp/$n/real_time"
        "lab/chain/f32/strict/k1/convert/$n/real_time"
        foreach ($k in 1,2,3,4,8) {
            foreach ($layout in 'aos','soa','pack','mixed','stride3','block64','block256','compose') {
                "lab/chain/f32/strict/k$k/$layout/$n/real_time"
            }
        }
        foreach ($path in $paths) {
            "lab/scene/f32/strict/soa/$path/$n/real_time"
            foreach ($type in 'f32','f64') {
                foreach ($op in 'length/strict','rsqrt/strict','normalize/checked','compare/bits','select/bits','sphere/checked') {
                    $job,$policy=$op.Split('/')
                    "lab/$job/$type/$policy/soa/$path/$n/real_time"
                }
                if ($path -match '128|256') {"lab/xyz/$type/strict/soa/$path/$n/real_time"}
            }
            foreach ($op in 'unorm8','snorm8','unorm16','snorm16') {"lab/$op/f32/bits/soa/$path/$n/real_time"}
            "lab/rsqrt/f32/portable/soa/$path/$n/real_time"
            if ($path -ne 'cpp') {"lab/rsqrt/f32/native/soa/$path/$n/real_time"}
        }
    }
    foreach ($type in 'f32','f64') {
        foreach ($path in $paths) {
            foreach ($n in 8,257,65536) {"lab/full/$type/strict/soa/$path/$n/real_time"}
        }
        foreach ($path in 'public','baseline','cpp','sse2','avx2','highway','xsimd') {
            foreach ($n in 0,1,2,3,4,5,6,7,8,9,15,16,17,257,1024,65536,2097152) {"lab/xyz/$type/strict/soa/$path/$n/real_time"}
        }
    }
    $patterns='periodic','grouped','random','uniform','alternating'
    foreach ($path in $paths) {
        foreach ($pattern in $patterns) {
            "lab/select/f32/bits/$pattern/$path/65536/real_time"
            "lab/sphere/f32/checked/$pattern/$path/65536/real_time"
        }
        if ($path -eq 'cpp') {continue}
        $last=if ($path -match '128|sse2') {3} else {7}
        foreach ($pattern in ($patterns + @(0..$last | ForEach-Object {"lane$_"}))) {
            "lab/rsqrt/f32/native/$pattern/$path/65536/real_time"
            if ($path -in 'sse2','avx2') {"lab/rsqrt/f32/native/$pattern/$path-blocks/65536/real_time"}
        }
    }
}
if ($ListOnly) {Get-QualificationCases;return}
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$cases="$root/build/p01/expected-$([guid]::NewGuid()).txt"
Get-QualificationCases | Set-Content $cases
$filter='^lab/(xyz/.*/(public|baseline|cpp|sse2|avx2|highway|xsimd)/[0-9]+|[^/]+/[^/]+/[^/]+/soa/[^/]+/(257|65536)|chain/.+|scene/.+|full/.+|mask/.+|[^/]+/f32/[^/]+/(periodic|grouped|uniform|random|alternating|lane[0-7])/.*/65536)/real_time$'
foreach ($cc in 'cl','clang-cl') {
    $dir=& "$PSScriptRoot/build.ps1" -Compiler $cc -Profile release-batch-compare -WithBaseline -Report
    $exe="$dir/almond-math-google-benchmarks.exe"
    $available=& $exe "--benchmark_filter=$filter" --benchmark_list_tests=true
    if ($LASTEXITCODE -or (Compare-Object (Get-Content $cases) $available)) {throw "Incomplete qualification matrix for $cc"}
    foreach ($iteration in 1,2) {
        & "$PSScriptRoot/run.ps1" -Profile "final-$cc" -Exe $exe -BuildInfo "$dir/build.json" -Cases $cases -Filter $filter -Seconds 0.001 -Processor $Processor
    }
}
