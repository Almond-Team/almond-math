#Requires -Version 7.2
[CmdletBinding()]
param([switch]$AlreadyBuilt, [ValidateRange(0,62)][int]$Processor = 0)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$protocol = (Get-Content "$PSScriptRoot/../spectral/controls.json" -Raw | ConvertFrom-Json).timing
$sizes = 1,3,4,5,7,8,9,15,16,17,257,65536
$expected = @(
    foreach ($n in $sizes) {
        foreach ($path in 'scalar','cpp','public') { "lab/xyz/f32/strict/soa/$path/$n/real_time" }
    }
    foreach ($k in $protocol.reuse) {
        foreach ($layout in 'aos','soa','stride3','pack') {
            foreach ($n in 257,65536) { "lab/chain/f32/strict/k$k/$layout/$n/real_time" }
        }
    }
)
$filter = '^lab/(xyz/f32/strict/soa/(scalar|cpp|public)/(' + ($sizes -join '|') +
    ')|chain/f32/strict/k(' + ($protocol.reuse -join '|') + ')/(aos|soa|stride3|pack)/(257|65536))/real_time$'
$evidence = foreach ($cc in 'cl','clang-cl') {
    $dir = "$root/build/spectral/batch/$cc"
    if (!$AlreadyBuilt) {
        $null = & "$PSScriptRoot/build.ps1" -Compiler $cc -Report -SpectralControls
    }
    $exe = "$dir/almond-math-google-benchmarks.exe"
    $build = Get-Content "$dir/build.json" -Raw | ConvertFrom-Json
    foreach ($item in $build.hashes) {
        if ((Get-FileHash -LiteralPath $item.Path).Hash -cne $item.Hash) { throw "Stale build $($item.Path)" }
    }
    $asm = Get-Content "$dir/cpp.asm" -Raw
    $scalar = Get-Content "$dir/scalar_xyz.asm" -Raw
    if ($scalar -notmatch '\b(v?mulss)\b' -or $scalar -match '\bv?(mul|add)ps\b') { throw "Invalid scalar control $cc" }
    $symbols = @($asm -split '(?m)(?=^0+ <)' | Where-Object { $_ -match '^0+ <.*dense<float>' })
    if (!$symbols.Count) {
        $symbols = @($asm -split '(?m)(?=^0+ <)' | Where-Object { $_ -match '^0+ <.*ordinary<float>' })
    }
    if (!$symbols.Count) { throw "No float SoA symbol for $cc" }
    $packed = [bool](($symbols -join ' ') -match '\bv?mulps\b' -and ($symbols -join ' ') -match '\bv?addps\b')
    $remarks = @(Select-String -Path "$dir/benchmarks.log" -Pattern 'batch_dense\.hpp.*(C5001|vectorized loop \(vectorization width)' |
        ForEach-Object { $_.Line })
    $available = & $exe "--benchmark_filter=$filter" --benchmark_list_tests=true
    if ($LASTEXITCODE -or (Compare-Object $expected $available)) { throw "Incomplete $cc control matrix" }
    $expected | Set-Content "$dir/controls.txt"
    $runs = foreach ($series in 1..$protocol.series) {
        & "$PSScriptRoot/run.ps1" -Profile "spectral-$cc" -Exe $exe -BuildInfo "$dir/build.json" -Cases "$dir/controls.txt" `
            -Filter $filter -Seconds 0.001 -Repetitions $protocol.repetitions -Processor $Processor
    }
    [pscustomobject]@{
        compiler=$cc; runs=@($runs); scalarVerified=$true; vectorized=($packed -and $remarks.Count -gt 0)
        remarks=$remarks; packedMath=$packed; cases=$expected.Count; assembly=(Get-FileHash "$dir/cpp.asm").Hash
    }
}
$evidence | ConvertTo-Json -Depth 6 | Set-Content "$root/build/spectral/batch/evidence.json"
$evidence | Format-Table compiler,scalarVerified,vectorized,packedMath,cases
