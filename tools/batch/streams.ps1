#Requires -Version 7.2
[CmdletBinding()]
param([switch]$AlreadyBuilt, [ValidateRange(0,62)][int]$Processor = 0)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$protocol = (Get-Content "$PSScriptRoot/../spectral/controls.json" -Raw | ConvertFrom-Json).timing
$expected = @(
    foreach ($path in 'scalar','public','mask','compact','prepared') {
        foreach ($size in 1,7,31,32,33,63,64,65,257,65536) {
            foreach ($fill in 1,4) {
                foreach ($stride in 1,3) {
                    foreach ($reuse in $protocol.reuse) {
                        if ($size -in 257,65536 -or ($stride -eq 1 -and $reuse -eq 1)) {
                            "streams/$path/$stride/$fill/$reuse/$size/real_time"
                        }
                    }
                }
            }
        }
    }
)
$filter = '^streams/'
$evidence = foreach ($cc in 'cl','clang-cl') {
    $dir = "$root/build/spectral/batch/$cc"
    if (!$AlreadyBuilt) {
        $null = & "$PSScriptRoot/build.ps1" -Compiler $cc -Report -SpectralControls
    }
    $binary = "$dir/almond-math-google-benchmarks.exe"
    $build = Get-Content "$dir/build.json" -Raw | ConvertFrom-Json
    foreach ($item in $build.hashes) {
        if ((Get-FileHash -LiteralPath $item.Path).Hash -cne $item.Hash) { throw "Stale build $($item.Path)" }
    }
    $available = & $binary "--benchmark_filter=$filter" --benchmark_list_tests=true
    if ($LASTEXITCODE -or (Compare-Object $expected $available)) { throw "Incomplete stream matrix for $cc" }
    $expected | Set-Content "$dir/streams.txt"
    $asm = Get-Content "$dir/stream_soa.asm" -Raw
    $scalar = Get-Content "$dir/stream_scalar.asm" -Raw
    if ($scalar -notmatch '\bi?mul[lq]?\b' -or $scalar -match '\bv?pmul(udq|l[qd])\b') { throw "Invalid scalar control for $cc" }
    $remarks = @(Select-String -Path "$dir/benchmarks.log" -Pattern 'stream_soa\.cpp.*(C5001|vectorized loop \(vectorization width)' |
        ForEach-Object { $_.Line })
    $packed = $asm -match '\bv?pmul(udq|ld)\b' -and $asm -match '\bv?(pxor|xorps)\b'
    $runs = foreach ($series in 1..$protocol.series) {
        & "$PSScriptRoot/run.ps1" -Profile "streams-$cc" -Exe $binary -BuildInfo "$dir/build.json" -Cases "$dir/streams.txt" `
            -Filter $filter -Seconds 0.001 -Repetitions $protocol.repetitions -Processor $Processor
    }
    [pscustomobject]@{
        compiler=$cc; runs=@($runs); scalarVerified=$true; packedMath=$packed
        remarks=$remarks; cases=$expected.Count; assembly=(Get-FileHash "$dir/stream_soa.asm").Hash
    }
}
$evidence | ConvertTo-Json -Depth 6 | Set-Content "$root/build/spectral/batch/streams.json"
$results = foreach ($item in $evidence) {
    $series=0
    foreach ($run in $item.runs) {
        ++$series
        foreach ($row in Get-Content "$run/summary.json" -Raw | ConvertFrom-Json) {
            $parts = $row.name.Split('/')
            $active = if ($parts[3] -eq '4') { $row.n } else { [Math]::Ceiling($row.n/4) }
            $words = $active*[int]$parts[4]
            [pscustomobject]@{
                compiler=$item.compiler; series=$series; path=$parts[1]; stride=$parts[2]; active=$active
                passes=$parts[4]; size=$row.n; wordsPerSecond=[Math]::Round(1e9*$words/$row.medianNsPerCall)
                q1Ns=[Math]::Round($row.q1*$row.n,3); medianNs=[Math]::Round($row.medianNsPerCall,3)
                q3Ns=[Math]::Round($row.q3*$row.n,3)
            }
        }
    }
}
$results | Export-Csv "$root/build/spectral/batch/streams.csv"
$evidence | Format-Table compiler,scalarVerified,packedMath,cases
