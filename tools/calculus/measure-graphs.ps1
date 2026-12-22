# One process per sample. Use -ExpectedCases to require a previously saved cases.txt.
# Encode input sizes and modes in run_name, budget_bytes or param_* counters.
param(
    [Parameter(Mandatory)][string]$Current,
    [string]$Previous,
    [string]$Output = (Join-Path $PSScriptRoot '../../build/graph-measurements'),
    [ValidateRange(1,1000)][int]$Rounds = 12,
    [long]$Affinity = 0,
    [string]$Filter = '^ad/(camera/(record|reserved_record|finalize|raw_finalize|cold|raw_cold|var_cold|workspace/|cache/|plan/|var_replay/)|reverse/)',
    [ValidateRange(1,60000)][int]$Milliseconds = 50,
    [string]$ExpectedCases
)
$ErrorActionPreference = 'Stop'
$targets = @{ current = (Resolve-Path -LiteralPath $Current).Path }
if ($Previous) { $targets.previous = (Resolve-Path -LiteralPath $Previous).Path }
$folder = [IO.Directory]::CreateDirectory($Output).FullName

$cases = if ($ExpectedCases) {
    Get-Content -LiteralPath $ExpectedCases -Encoding utf8
} else {
    $reference = if ($Previous) { $targets.previous } else { $targets.current }
    & $reference "--benchmark_filter=$Filter" '--benchmark_list_tests=true'
    if ($LASTEXITCODE) { throw "Cannot enumerate cases from $reference" }
}
$series = [Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
foreach ($case in $cases) {
    if (!$case.Trim() -or $series.ContainsKey($case)) { throw "Empty or duplicate expected case '$case'" }
    $series[$case] = @{
        previous = [Collections.Generic.List[object]]::new()
        current = [Collections.Generic.List[object]]::new()
    }
}
if (!$series.Count) { throw "No cases selected by $Filter" }
$cases | Set-Content -LiteralPath (Join-Path $folder 'cases.txt') -Encoding utf8
$builds = foreach ($label in $targets.Keys) {
    [pscustomobject]@{ build = $label; binary = $targets[$label]; sha256 = (Get-FileHash -LiteralPath $targets[$label]).Hash }
}
@{ builds = @($builds); filter = $Filter; rounds = $Rounds; milliseconds = $Milliseconds; affinity = $Affinity } |
    ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $folder 'run.json') -Encoding utf8

$duration = ($Milliseconds / 1000.0).ToString([Globalization.CultureInfo]::InvariantCulture)
$process = [Diagnostics.Process]::GetCurrentProcess()
if ($Affinity) { $original = $process.ProcessorAffinity }
try {
    if ($Affinity) { $process.ProcessorAffinity = [IntPtr]$Affinity }
    for ($i = 1; $i -le $Rounds; ++$i) {
        $order = if ($i % 2) { 'previous','current' } else { 'current','previous' }
        foreach ($label in $order) {
            if (!$targets.ContainsKey($label)) { continue }
            $exe = $targets[$label]
            $prefix = Join-Path $folder "$label-$i"
            $before = [IO.File]::GetLastWriteTimeUtc("$prefix.json")
            & $exe "--benchmark_filter=$Filter" "--benchmark_min_time=$($duration)s" '--benchmark_enable_random_interleaving=true' "--benchmark_out=$prefix.json" '--benchmark_out_format=json' *> "$prefix.log"
            if ($LASTEXITCODE -or $before -eq [IO.File]::GetLastWriteTimeUtc("$prefix.json")) {
                throw "Benchmark failed or no fresh JSON was written. See $prefix.log"
            }
        }
        Write-Output "Completed round $i of $Rounds"
    }
} finally {
    if ($Affinity) { $process.ProcessorAffinity = $original }
}

function Get-GraphMedian([double[]]$Values) {
    [Array]::Sort($Values)
    $middle = $Values.Length -shr 1
    return ($Values[$middle] + $Values[$Values.Length - 1 - $middle]) / 2
}

# One expected row per complete run_name (including arguments and timing mode), build and round.
$invalid = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$issues = [Collections.Generic.List[string]]::new()
function Add-GraphIssue([string]$Case, [string]$Reason) {
    [void]$invalid.Add($Case)
    $issues.Add("$label-$i.json [$Case] $Reason")
}
$metadata = 'name','family_index','per_family_instance_index','run_name','run_type','repetitions','repetition_index',
            'threads','iterations','real_time','cpu_time','time_unit','label','error_occurred','error_message','skipped'
$columns = [Collections.Generic.SortedSet[string]]::new()
foreach ($key in 'recomputed','backward','hits','max_err','ns_per_operation') { [void]$columns.Add($key) }
$samples = foreach ($label in 'previous','current') {
    if (!$targets.ContainsKey($label)) { continue }
    for ($i = 1; $i -le $Rounds; ++$i) {
        $file = Join-Path $folder "$label-$i.json"
        $rows = (Get-Content -Raw -LiteralPath $file | ConvertFrom-Json).benchmarks
        $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        foreach ($r in $rows) {
            $case = [string]$r.run_name
            if (!$series.ContainsKey($case)) { Add-GraphIssue $case 'Unexpected case'; continue }
            if (!$seen.Add($case)) { Add-GraphIssue $case 'Duplicate sample'; continue }
            if ($r.error_occurred -or $r.skipped -or $r.errors -gt 0 -or $r.time_unit -ne 'ns' -or
                $r.run_type -ne 'iteration' -or $r.repetitions -ne 1 -or $r.repetition_index -ne 0 -or
                $r.iterations -lt 1 -or $r.threads -lt 1 -or $r.real_time -le 0 -or ![double]::IsFinite($r.real_time)) {
                Add-GraphIssue $case "Invalid or failed sample. $($r.error_message)"
                continue
            }
            $sample = [ordered]@{
                build = $label; round = $i; name = $case -creplace '/(manual_time|real_time)$',''
                run_name = $case; ns = [double]$r.real_time; threads = $r.threads; iterations = $r.iterations
            }
            $parameters = @("threads=$($r.threads)")
            foreach ($property in $r.PSObject.Properties) {
                $key = $property.Name
                if ($key -in $metadata) { continue }
                if ($key -match '^(param_.*|(cache_)?budget(_bytes)?)$') { $parameters += "$key=$($property.Value)" }
                if ($null -eq $property.Value -or ![double]::IsFinite($property.Value)) {
                    Add-GraphIssue $case "Invalid counter $key"
                    continue
                }
                [void]$columns.Add($key)
                $sample[$key] = $property.Value
            }
            $signature = ($parameters | Sort-Object) -join ','
            $group = $series[$case]
            if (!$group.signature) { $group.signature = $signature }
            if ($group.signature -cne $signature) {
                Add-GraphIssue $case "Parameters differ. Expected $($group.signature), got $signature"
            }
            $count = if ($null -ne $r.operations) { $r.operations } else { $r.executed }
            if ($count -gt 0) { $sample.ns_per_operation = $sample.ns / $count }
            $row = [pscustomobject]$sample
            $group[$label].Add($row)
            $row
        }
        foreach ($case in $cases) {
            if (!$seen.Contains($case)) { Add-GraphIssue $case 'Missing sample' }
        }
    }
}

# Only complete series can participate in comparisons. Keep independent results even on failure.
$summary = foreach ($case in $cases) {
    if ($invalid.Contains($case)) { continue }
    foreach ($label in $targets.Keys) {
        $rows = $series[$case][$label]
        $values = [double[]]$rows.ns
        $median = Get-GraphMedian $values
        $result = [ordered]@{
            build = $label; name = $rows[0].name; run_name = $case; samples = $Rounds
            median_ns = [Math]::Round($median, 3)
            min_ns = [Math]::Round($values[0], 3)
            max_ns = [Math]::Round($values[-1], 3)
        }
        foreach ($key in $columns) {
            $data = @(foreach ($row in $rows) { if ($null -ne $row.$key) { $row.$key } })
            if ($data.Count -eq $Rounds) {
                $result[$key] = if ($key -eq 'max_err') { ($data | Measure-Object -Maximum).Maximum }
                                else { Get-GraphMedian $data }
            }
        }
        [pscustomobject]$result
    }
}
$paired = foreach ($case in $cases) {
    if (!$Previous -or $invalid.Contains($case)) { continue }
    $group = $series[$case]
    $changes = [double[]]@(for ($i = 0; $i -lt $Rounds; ++$i) {
        ($group.current[$i].ns / $group.previous[$i].ns - 1) * 100
    })
    $median = Get-GraphMedian $changes
    [pscustomobject]@{
        name = $group.current[0].name; run_name = $case; pairs = $Rounds
        median_change_pct = $median; min_change_pct = $changes[0]; max_change_pct = $changes[-1]
    }
}

function Export-GraphResults($Rows, $Name, $Fields) {
    $culture = [Threading.Thread]::CurrentThread.CurrentCulture
    try {
        [Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
        $path = Join-Path $folder $Name
        if ($Rows) {
            $Rows | Select-Object -Property $Fields | Export-Csv -LiteralPath $path
        } else {
            ($Fields -join ',') | Set-Content -LiteralPath $path
        }
    } finally {
        [Threading.Thread]::CurrentThread.CurrentCulture = $culture
    }
}
$fields = @('build','round','name','run_name','ns','threads','iterations') + @($columns)
Export-GraphResults $samples 'samples.csv' $fields
$fields = @('build','name','run_name','samples','median_ns','min_ns','max_ns') + @($columns)
Export-GraphResults ($summary | Sort-Object name,build) 'summary.csv' $fields
Export-GraphResults $paired 'paired.csv' @('name','run_name','pairs','median_change_pct','min_change_pct','max_change_pct')
Set-Content -LiteralPath (Join-Path $folder 'issues.txt') -Value $issues
if ($issues.Count) {
    throw "Incomplete graph comparison. $($issues[0]) See $folder/issues.txt"
}
