# Exercise the measurement driver without building the C++ targets or using a wall clock.
$ErrorActionPreference = 'Stop'
$directory = [IO.Directory]::CreateDirectory((Join-Path $PSScriptRoot '../../build/graph-controls')).FullName
$driver = Join-Path $PSScriptRoot 'measure-graphs.ps1'
$fixture = Join-Path $directory 'series.ps1'
@'
if ($args -contains '--benchmark_list_tests=true') {
    'graph/hit/real_time'
    'graph/chain/16/manual_time'
    exit 0
}
$path = ($args | Where-Object { $_ -like '--benchmark_out=*' }) -replace '^--benchmark_out=', ''
$sample = [IO.Path]::GetFileNameWithoutExtension($path)
$round = [int]$sample.Split('-')[1]
$current = $sample -like 'current-*'
$duration = if ($current) { 16 + 32 * ($round - 1) } else { 32 * $round }
$base = @{ run_type = 'iteration'; iterations = 5; threads = 1; repetitions = 1; repetition_index = 0
           real_time = $duration; time_unit = 'ns' }
$hit = $base + @{ run_name = 'graph/hit/real_time'; executed = 0; hits = 1 }
$chain = $base + @{ run_name = 'graph/chain/16/manual_time'; executed = 16; param_length = 16
                    evicted = 2; budget_bytes = 8; cached_bytes = 8; max_err = 0.001 * $round }
$rows = @($hit, $chain)
$mode = Split-Path -Leaf (Split-Path -Parent $path)
if ($current -and $mode -eq 'absent') { $rows = @($hit) }
if ($sample -eq 'current-2') {
    switch ($mode) {
        'missing'   { $rows = @($hit) }
        'duplicate' { $rows += $chain }
        'parameter' { $chain.param_length = 32 }
        'budget'    { $chain.budget_bytes = 16 }
        'error'     { $chain.errors = 1 }
    }
}
@{ benchmarks = $rows } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $path
exit 0
'@ | Set-Content -LiteralPath $fixture

$options = @{ Current = $fixture; Previous = $fixture; Rounds = 2; Filter = '^graph/' }
$output = Join-Path $directory 'valid'
& $driver @options -Output $output
$samples = Import-Csv -LiteralPath "$output/samples.csv"
$summary = Import-Csv -LiteralPath "$output/summary.csv"
$paired = Import-Csv -LiteralPath "$output/paired.csv"
if ($samples.Count -ne 8 -or $summary.Count -ne 4 -or $paired.Count -ne 2) { throw 'Incomplete valid fixture' }
foreach ($row in $summary) {
    if ($row.name -eq 'graph/hit') {
        if ($row.ns_per_operation -or $row.executed -ne '0' -or $row.hits -ne '1') { throw 'Bad zero-work sample' }
    } else {
        $cost = if ($row.build -eq 'current') { 2.0 } else { 3.0 }
        if ([double]$row.ns_per_operation -ne $cost -or [double]$row.max_err -ne 0.002 -or
            $row.evicted -ne '2' -or $row.cached_bytes -ne '8') { throw 'Lost counters or incorrect median' }
    }
}
# Paired changes are -50% and -25%. The ratio of separate medians would give -33.3%.
foreach ($pair in $paired) {
    if ([double]$pair.median_change_pct -ne -37.5 -or $pair.min_change_pct -ne '-50' -or
        $pair.max_change_pct -ne '-25') { throw 'Incorrect paired time change' }
}

$options.ExpectedCases = Join-Path $output 'cases.txt'
foreach ($mode in 'missing','absent','duplicate','parameter','budget','error') {
    $output = Join-Path $directory $mode
    try {
        & $driver @options -Output $output | Out-Null
        throw "Accepted $mode"
    } catch {
        if ($_.Exception.Message -notlike 'Incomplete graph comparison.*graph/chain/16/*') { throw }
    }
    $pairs = @(Import-Csv -LiteralPath "$output/paired.csv")
    if ($pairs.Count -ne 1 -or $pairs[0].name -ne 'graph/hit') { throw "Invalid independent pair for $mode" }
}
Write-Output 'Validated counters, zero-work samples, paired medians and six invalid series'
