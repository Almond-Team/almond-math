#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile = 'release-benchmarks', [ValidateSet('laws','surface','sh','psh')][string]$Suite='laws')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$bin = "$root/build/almond/xmake/profile-$Profile/artifacts/bin"
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/$Profile").FullName
$cases = switch ($Suite) {
    psh { foreach ($op in 'eval','rotate','filter') {foreach ($n in 1,3,16,128) {foreach($layout in 'scalar','aos','soa') {"$op/$n/$layout"}}} }
    sh { foreach ($op in 'eval','rotate','project') {foreach ($layout in 'aos','soa','block') {"$op/$layout"}} }
    laws { 'prefix','cdf/scalar','cdf/batch','alias/scalar','alias/batch','factor','merge' }
    surface { 'dense','stride','soa','dense/light','stride/light','soa/light' }
}
& "$bin/almond-math-google-benchmarks.exe" "--benchmark_filter=^$Suite/" --benchmark_min_time=0.005s --benchmark_repetitions=15 --benchmark_out_format=json "--benchmark_out=$dir/$Suite.json" *> "$dir/$Suite.log"
if ($LASTEXITCODE) {throw "Benchmark failed, see $dir/$Suite.log"}
$rows = @((Get-Content "$dir/$Suite.json" -Raw | ConvertFrom-Json).benchmarks | Where-Object run_type -eq iteration)
$result = foreach ($case in $cases) {
    foreach ($phase in 'prepare','first','repeat','total') {
        $key = "$Suite/$case/$phase/manual_time"
        $samples = @($rows | Where-Object name -CEQ $key)
        if ($samples.Count -ne 15 -or @($samples.repetition_index | Sort-Object -Unique).Count -ne 15) {
            throw "Missing or duplicate benchmark $key"
        }
        foreach ($r in $samples) {
            if ($r.error_occurred -or $r.skipped -or $r.time_unit -ne 'ns' -or ![double]::IsFinite($r.real_time) -or
                $r.real_time -le 0 -or $null -eq $r.peak_live_bytes -or $null -eq $r.allocations -or
                ($phase -in 'first','repeat' -and ($r.allocations -ne 0 -or $r.bytes -ne 0))) {
                throw "Invalid measurement $key"
            }
        }
        $ns = $samples.real_time | Sort-Object
        [pscustomobject]@{name=$case;phase=$phase;q1_ns=[math]::Round($ns[3]);median_ns=[math]::Round($ns[7]);q3_ns=[math]::Round($ns[11]);
            items=$r.kernel_items;model_flops=$r.kernel_model_flops;allocs=$r.allocations;bytes=$r.bytes;peak=$r.peak_live_bytes}
    }
}
if ($rows.Count -ne 15*$result.Count) {throw 'Unexpected cases'}
$result | Export-Csv "$dir/$Suite.csv"
$result | Format-Table
