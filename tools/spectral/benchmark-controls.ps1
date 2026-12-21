#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile = 'release-benchmarks')
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$bin = "$root/build/almond/xmake/profile-$Profile/artifacts/bin"
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/$Profile").FullName
& "$bin/almond-math-google-benchmarks.exe" '--benchmark_filter=^spectral/(sampling|fourier)/' --benchmark_min_time=0.005s --benchmark_out_format=json "--benchmark_out=$dir/google.json"
if ($LASTEXITCODE) {throw 'Google Benchmark failed'}
& "$bin/almond-math-catch2-benchmarks.exe" '[spectral-controls]' --benchmark-samples 5 --benchmark-warmup-time 10 > "$dir/catch2.log"
if ($LASTEXITCODE) {throw 'Catch2 failed'}
$rows = (Get-Content "$dir/google.json" -Raw | ConvertFrom-Json).benchmarks
foreach ($family in 'fourier','sampling') {
    $items = if ($family -eq 'fourier') { 64 } else { 256 }
    $bytes = if ($family -eq 'fourier') { 1024 } else { 32 }
    foreach ($phase in 'prepare','first','repeat','total') {
        $key = "spectral/$family/$phase/manual_time"
        $match = @($rows | Where-Object name -CEQ $key)
        if ($match.Count -ne 1 -or !(Select-String -Quiet -LiteralPath "$dir/catch2.log" -SimpleMatch "$family $phase")) {
            throw "Missing or duplicate benchmark $key"
        }
        $r = $match[0]
        $alloc = [int]($phase -in 'prepare','total')
        $run = [int]($phase -ne 'prepare')
        if ($r.error_occurred -or $r.skipped -or $r.allocations -ne $alloc -or $r.bytes -ne $bytes*$alloc -or
            $r.peak_live_bytes -ne $bytes -or $r.kernel_items -ne $items*$run -or $r.kernel_model_flops -ne 256*$run) {
            throw "Accounting mismatch in $key"
        }
    }
}
Write-Output "Both runners verified in $dir"
