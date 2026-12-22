#Requires -Version 7.2
# Rebuild the publication tables from measure-graphs.ps1 and the two memory probes.
param(
    [string]$Root = 'build/typed-graph',
    [string]$Output = 'docs'
)
$ErrorActionPreference = 'Stop'
$raw = [Collections.Generic.List[object]]::new()
$hashes = @{}

function Assert-GraphStatistics([double[]]$Values, $Row, [string]$Field) {
    # Never sort the sample array in place. Paired changes require the original round order.
    $sorted = @($Values | Sort-Object)
    $middle = $sorted.Count -shr 1
    $expected = @{
        min = $sorted[0]
        median = ($sorted[$middle] + $sorted[$sorted.Count - 1 - $middle]) / 2
        max = $sorted[-1]
    }
    foreach ($stat in $expected.Keys) {
        $key = "${stat}_$Field"
        $value = $expected[$stat]
        if ($Field -eq 'ns') { $value = [Math]::Round($value, 3) }
        if (!$Row.$key -or ![double]::IsFinite([double]$Row.$key) -or
            [Math]::Abs([double]$Row.$key - $value) -gt 1e-10) {
            throw "$($Row.run_name) $($Row.build) $key differs from samples.csv"
        }
    }
}

function Read-GraphSeries([string]$Series, [string]$Pattern) {
    $directory = Join-Path $Root $Series
    if (Get-Content -LiteralPath "$directory/issues.txt") { throw "Unresolved issues in $directory" }
    $run = Get-Content -LiteralPath "$directory/run.json" -Raw | ConvertFrom-Json
    $rounds = [int]$run.rounds
    $paired = $Series -ne 'read'
    $builds = if ($paired) { 'previous','current' } else { 'current' }
    foreach ($build in $builds) {
        $hash = @($run.builds | Where-Object build -eq $build).sha256
        # A regression check may pair the same current executable with the pre-typing baseline.
        $identity = if ($Series -eq 'original' -and $build -eq 'previous') { 'original' } else { $build }
        if (!$hash -or ($hashes.ContainsKey($identity) -and $hashes[$identity] -ne $hash)) {
            throw "Inconsistent benchmark identity for $build in $directory"
        }
        $hashes[$identity] = $hash
    }
    $names = @(Get-Content -LiteralPath "$directory/cases.txt")
    if ($rounds -lt 1 -or !$names.Count -or ($names -cnotmatch $Pattern) -or
        ($Series -eq 'paired' -and $names.Count -ne 73) -or ($Series -eq 'read' -and $names.Count -ne 2) -or
        ($Series -in 'ad','stability' -and $names.Count -ne 5) -or
        ($Series -in 'control','original' -and $names.Count -ne 19)) {
        throw "Unexpected cases or rounds in $directory"
    }
    $samples = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($name in $names) {
        foreach ($build in $builds) { $samples.Add("$build/$name", [double[]]::new($rounds)) }
    }
    foreach ($row in Import-Csv -LiteralPath "$directory/samples.csv") {
        $values = $samples["$($row.build)/$($row.run_name)"]
        $index = [int]$row.round - 1
        if (!$values -or $index -lt 0 -or $index -ge $rounds -or $values[$index] -ne 0 -or
            [double]$row.ns -le 0 -or ![double]::IsFinite([double]$row.ns)) {
            throw "Unexpected or duplicate sample $Series $($row.build) $($row.run_name) round $($row.round)"
        }
        $values[$index] = [double]$row.ns
        $raw.Add([pscustomobject]@{
            series = $Series; build = $row.build; round = $row.round; run_name = $row.run_name
            ns = $row.ns; iterations = $row.iterations
        })
    }
    $changes = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($row in Import-Csv -LiteralPath "$directory/paired.csv") {
        $name = $row.run_name
        if (!$paired -or !$samples.ContainsKey("previous/$name") -or [int]$row.pairs -ne $rounds) {
            throw "Unexpected pair $Series $name"
        }
        $changes.Add($name, $row)
    }
    $present = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($row in Import-Csv -LiteralPath "$directory/summary.csv") {
        $key = "$($row.build)/$($row.run_name)"
        if (!$present.Add($key)) { throw "Duplicate summary for $key" }
        $values = $samples[$key]
        if (!$values -or ($values -contains 0.0) -or [int]$row.samples -ne $rounds) {
            throw "Incomplete series $Series $key"
        }
        Assert-GraphStatistics $values $row 'ns'
        $record = [ordered]@{series = $Series}
        foreach ($field in $row.PSObject.Properties) { $record[$field.Name] = $field.Value }
        if ($paired -and $row.build -eq 'current') {
            $name = $row.run_name
            $pair = $changes[$name]
            if (!$pair) { throw "Missing comparison for $Series $name" }
            $previous = $samples["previous/$name"]
            if (!$previous -or ($previous -contains 0.0)) { throw "Missing reference for $Series $name" }
            $delta = for ($i = 0; $i -lt $rounds; ++$i) { ($values[$i] / $previous[$i] - 1) * 100 }
            Assert-GraphStatistics $delta $pair 'change_pct'
            foreach ($field in 'pairs','median_change_pct','min_change_pct','max_change_pct') {
                $record[$field] = $pair.$field
            }
        }
        [pscustomobject]$record
    }
    if ($present.Count -ne $samples.Count) { throw "Missing summary rows for $Series" }
}

$timings = @(
    Read-GraphSeries 'paired' '^(graph|scene)/'
    Read-GraphSeries 'read' '^graph_read/(ref|copy)/'
    Read-GraphSeries 'ad' '^ad/reverse/'
    if (Test-Path -LiteralPath "$Root/control/run.json") { Read-GraphSeries 'control' '^(graph|scene)/' }
    if (Test-Path -LiteralPath "$Root/original/run.json") { Read-GraphSeries 'original' '^(graph|scene)/' }
    if (Test-Path -LiteralPath "$Root/stability/run.json") {
        Read-GraphSeries 'stability' '^graph/(lifecycle/(context|first|warm|update)/|chain/plan/256/)'
    }
)
$memoryKeys = @{}
$memory = foreach ($build in 'previous','current') {
    $rows = Import-Csv -LiteralPath "$Root/$build/memory.csv"
    $keys = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($row in $rows) {
        $key = "$($row.case)/$($row.size)/$($row.budget)/$($row.stage)"
        if (!$keys.Add($key) -or ($row.stage -eq 'release_plan' -and $row.live -ne '0')) {
            throw "Duplicate or unbalanced measurement $build/$key"
        }
    }
    if (!$keys.Count) { throw "Missing memory measurements for $build" }
    $memoryKeys[$build] = $keys
    $rows | Select-Object @{Name='build';Expression={$build}},*
}
# A pre-typing baseline may lack the read_ref measurements.
foreach ($key in $memoryKeys.current) {
    if (!$memoryKeys.previous.Remove($key) -and $key -notlike 'array/*/read_ref') {
        throw "Missing previous memory measurement $key"
    }
}
if ($memoryKeys.previous.Count) { throw "Missing current memory measurements: $($memoryKeys.previous -join ', ')" }

# Estimate a fixed-input query with no cache. Use one bind and one copy per read.
# The separate update benchmark invalidates a full cache, so it is excluded here.
Write-Output 'Synthetic lifecycle/256 (ns) = nodes + edges + finalize + context + bind + first + (N - 1) * warm + N * read'
foreach ($build in 'previous','current') {
    $phase = @{}
    foreach ($row in $timings) {
        if ($row.series -eq 'paired' -and $row.build -eq $build -and $row.name -match '^graph/lifecycle/(.+)$' -and
            $row.param_length -eq '256' -and $row.budget_bytes -eq '0') {
            $phase.Add($Matches[1], [double]$row.median_ns)
        }
    }
    foreach ($key in 'nodes','edges','finalize','context','bind','first','warm','read') {
        if (!$phase.ContainsKey($key)) { throw "Missing lifecycle phase $key for $build" }
    }
    $prepare = $phase.nodes + $phase.edges + $phase.finalize + $phase.context + $phase.bind
    foreach ($n in 1,10,100) {
        $total = $prepare + $phase.first + ($n - 1) * $phase.warm + $n * $phase.read
        Write-Output "$build N=$n $([Math]::Round($total, 3)) ns"
    }
}

# Export the union of counters. Missing counters must stay empty, especially for current-only series.
$fields = $timings | ForEach-Object { $_.PSObject.Properties.Name } | Select-Object -Unique
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$timings | Select-Object -Property $fields | Export-Csv -UseQuotes AsNeeded -LiteralPath "$Output/typed-graph-timings.csv"
$memory | Export-Csv -UseQuotes AsNeeded -LiteralPath "$Output/typed-graph-memory.csv"
$raw | Export-Csv -UseQuotes AsNeeded -LiteralPath "$Output/typed-graph-samples.csv"
Write-Output "Validated $($timings.Count) timings and exported $($memory.Count) memory rows"
