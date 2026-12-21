#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile = 'release-benchmarks')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/$Profile/tangents").FullName
$binary = "$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-google-benchmarks.exe"
$results = foreach ($seams in 0,50,100) {
    foreach ($phase in 'direct','prepare','generate','split') {
        $file = "$dir/$phase-$seams.json"
        $case = "tangents/$phase/$seams"
        & $binary "--benchmark_filter=^${case}$" --benchmark_min_time=0.05s --benchmark_repetitions=5 --benchmark_out_format=json "--benchmark_out=$file" *> "$dir/$phase-$seams.log"
        if ($LASTEXITCODE) {throw "Failed to measure $case"}
        $data = (Get-Content $file -Raw | ConvertFrom-Json).benchmarks
        $samples = @($data | Where-Object run_type -EQ 'iteration')
        $median = $data | Where-Object aggregate_name -EQ 'median'
        if ($samples.Count -ne 5 -or $median.corners -ne 6144 -or $median.time_unit -ne 'ns' -or
            $median.cpu_time -le 0 -or $median.process_peak_bytes -le 0 -or
            ($phase -ne 'direct' -and $median.adapter_peak_bytes -le 0)) {throw "Invalid counters for $case"}
        [pscustomobject]@{
            seam_percent=$seams; phase=$phase; ns_per_corner=[Math]::Round($median.real_time/$median.corners,2)
            adapter_peak_bytes=$median.adapter_peak_bytes; allocations=$median.adapter_allocations
            process_peak_bytes=($samples.process_peak_bytes | Measure-Object -Maximum).Maximum
        }
    }
}
$results | Export-Csv "$dir/summary.csv"
$results | Format-Table
