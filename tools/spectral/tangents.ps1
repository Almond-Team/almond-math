#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile = 'release-benchmarks')
$ErrorActionPreference = 'Stop'
[System.Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/$Profile/tangents").FullName
$binary = "$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-google-benchmarks.exe"
$results = foreach ($seams in 0,50,100) {
    foreach ($phase in 'direct','triangles','prepare','generate','split') {
        $file = "$dir/$phase-$seams.json"
        $case = "tangents/$phase/$seams"
        & $binary "--benchmark_filter=^${case}$" --benchmark_min_time=0.15s --benchmark_repetitions=5 --benchmark_out_format=json "--benchmark_out=$file" *> "$dir/$phase-$seams.log"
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

# Interleave the paired kernel runs to reduce clock, temperature and process-order bias.
$file = "$dir/kernels.json"
& $binary '--benchmark_filter=^tangents/(grid/)?(direct|triangles)/[0-9]+$' --benchmark_min_time=0.15s `
    --benchmark_enable_random_interleaving=true --benchmark_repetitions=9 --benchmark_out_format=json `
    "--benchmark_out=$file" *> "$dir/kernels.log"
if ($LASTEXITCODE) {throw 'Failed to compare triangle kernels'}
$iterations = @((Get-Content $file -Raw | ConvertFrom-Json).benchmarks | Where-Object run_type -EQ 'iteration')
function Get-KernelTimes([string]$Name, [int]$Corners) {
    $rows = @($iterations | Where-Object run_name -CEQ $Name)
    if ($rows.Count -ne 9 -or (($rows.repetition_index | Sort-Object) -join ',') -ne '0,1,2,3,4,5,6,7,8') {
        throw "Incomplete sample for $Name"
    }
    foreach ($row in $rows) {
        if ($row.error_occurred -or $row.skipped -or $row.corners -ne $Corners -or $row.time_unit -ne 'ns' -or
            ![double]::IsFinite($row.real_time) -or $row.real_time -le 0) {throw "Invalid sample for $Name"}
        [math]::Round($row.real_time/$Corners,2)
    }
}
$comparison = foreach ($case in '0','50','100','grid/32','grid/128') {
    $prefix = if ($case.StartsWith('grid/')) {'tangents/grid'} else {'tangents'}
    $arg = $case.Split('/')[-1]
    $n = if ($prefix -eq 'tangents') {6144} else {6*[int]$arg*[int]$arg}
    $c = @(Get-KernelTimes "$prefix/direct/$arg" $n | Sort-Object)
    $cpp = @(Get-KernelTimes "$prefix/triangles/$arg" $n | Sort-Object)
    [pscustomobject]@{
        case=$case; corners=$n; c_q1=$c[2]; c_ns=$c[4]; c_q3=$c[6]
        cpp_q1=$cpp[2]; cpp_ns=$cpp[4]; cpp_q3=$cpp[6]; speedup=[math]::Round($c[4]/$cpp[4],2)
    }
}
$comparison | Export-Csv "$dir/kernels.csv" -UseQuotes Always
$comparison | Format-Table
if ($comparison | Where-Object { $_.cpp_ns -gt $_.c_ns }) {throw 'Triangle kernel median regression'}
