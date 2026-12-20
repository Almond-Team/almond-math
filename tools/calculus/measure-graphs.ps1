# Run one process per sample. Alternate the order of the two builds in successive pairs.
param(
    [Parameter(Mandatory)][string]$Current,
    [string]$Previous,
    [string]$Output = (Join-Path $PSScriptRoot '../../build/graph-measurements'),
    [ValidateRange(1,1000)][int]$Rounds = 12,
    [long]$Affinity = 0,
    [string]$Filter = '^ad/(camera/(record|reserved_record|finalize|raw_finalize|cold|raw_cold|var_cold|workspace/|cache/|plan/|var_replay/)|reverse/)',
    [ValidateRange(1,60000)][int]$Milliseconds = 50
)
$ErrorActionPreference = 'Stop'
$targets = @{ current = (Resolve-Path -LiteralPath $Current).Path }
if ($Previous) { $targets.previous = (Resolve-Path -LiteralPath $Previous).Path }
$folder = [IO.Directory]::CreateDirectory($Output).FullName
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
            & $exe "--benchmark_filter=$Filter" "--benchmark_min_time=$($duration)s" '--benchmark_enable_random_interleaving=true' "--benchmark_out=$prefix.json" '--benchmark_out_format=json' *> "$prefix.log"
            if ($LASTEXITCODE) { throw "Benchmark failed. See $prefix.log" }
            $rows = (Get-Content -Raw -LiteralPath "$prefix.json" | ConvertFrom-Json).benchmarks
            if (!$rows -or ($rows | Where-Object { $_.error_occurred -or $_.time_unit -ne 'ns' })) {
                throw "Invalid benchmark result. See $prefix.log"
            }
        }
        Write-Output "Completed round $i of $Rounds"
    }
} finally {
    if ($Affinity) { $process.ProcessorAffinity = $original }
}

$samples = foreach ($label in $targets.Keys) {
    for ($i = 1; $i -le $Rounds; ++$i) {
        $file = Join-Path $folder "$label-$i.json"
        foreach ($r in (Get-Content -Raw -LiteralPath $file | ConvertFrom-Json).benchmarks) {
            [pscustomobject]@{
                build = $label
                round = $i
                name = $r.run_name -replace '/(manual_time|real_time)$',''
                ns = [double]$r.real_time
                recomputed = $r.recomputed
                backward = $r.backward
                hits = $r.hits
                max_err = $r.max_err
            }
        }
    }
}
function Export-GraphResults($Rows, $Name) {
    $culture = [Threading.Thread]::CurrentThread.CurrentCulture
    try {
        [Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
        $Rows | Export-Csv -LiteralPath (Join-Path $folder $Name)
    } finally {
        [Threading.Thread]::CurrentThread.CurrentCulture = $culture
    }
}
Export-GraphResults $samples 'samples.csv'
$summary = foreach ($group in ($samples | Group-Object build,name)) {
    if ($group.Count -ne $Rounds) { throw "Incomplete series $($group.Name)" }
    $values = @($group.Group.ns | Sort-Object)
    $middle = [int][Math]::Floor($Rounds / 2)
    $median = ($values[$middle] + $values[$Rounds - 1 - $middle]) / 2
    $row = $group.Group[0]
    [pscustomobject]@{
        build = $row.build
        name = $row.name
        samples = $Rounds
        median_ns = [Math]::Round($median, 3)
        min_ns = [Math]::Round($values[0], 3)
        max_ns = [Math]::Round($values[-1], 3)
        recomputed = $row.recomputed
        backward = $row.backward
        hits = $row.hits
        max_err = ($group.Group | Measure-Object -Property max_err -Maximum).Maximum
    }
}
Export-GraphResults ($summary | Sort-Object name,build) 'summary.csv'
