#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$InputFile, [Parameter(Mandatory)][string]$Cases,
      [Parameter(Mandatory)][int]$Repetitions)

$ErrorActionPreference='Stop'
$required = @(Get-Content -LiteralPath $Cases | Where-Object { $_ })
if (!$required.Count -or ($required | Sort-Object -Unique).Count -ne $required.Count) { throw 'Empty or duplicate case list' }
$data = Get-Content -LiteralPath $InputFile -Raw | ConvertFrom-Json
$groups = @{}
foreach ($row in $data.benchmarks) {
    if ($row.error_occurred -or $row.skipped) { throw "Skipped or failed $($row.name) $($row.error_message)" }
    if ($row.run_type -ne 'iteration') { continue }
    $name = $row.run_name
    if (!$groups.ContainsKey($name)) { $groups[$name] = @{} }
    $index = $row.repetition_index
    if ($null -eq $index -and $Repetitions -eq 1) { $index = 0 }
    if ($null -eq $index -or $index -lt 0 -or $index -ge $Repetitions -or $groups[$name].ContainsKey($index)) {
        throw "Duplicate or invalid repetition for $name"
    }
    if ($row.time_unit -ne 'ns' -or $row.real_time -le 0 -or ![double]::IsFinite($row.real_time)) { throw "Invalid clock for $name" }
    $groups[$name][$index] = $row
}
if ($groups.Count -ne $required.Count) { throw 'Unexpected result count' }
foreach ($name in $required) {
    $samples = $groups[$name]
    if ($samples.Count -ne $Repetitions) { throw "Incomplete $name" }
    $first = $samples.Values | Select-Object -First 1
    # lab/operation/type/policy/layout/backend/size[/real_time]
    $parts = ($name -replace '/real_time$','').Split('/')
    $count = [long]$parts[-1]
    if ($count -lt 0) { throw "Negative size for $name" }
    $bytes = 0
    if ($parts[0] -eq 'lab') {
        if ($parts.Length -ne 7) { throw "Invalid lab identity $name" }
        foreach ($sample in $samples.Values) {
            if ($sample.label -cne $parts[5]) { throw "Fallback for $name to $($sample.label)" }
            if ($sample.bytes_per_element -ne $first.bytes_per_element) { throw "Inconsistent traffic for $name" }
        }
        $bytes = $first.bytes_per_element
    } elseif ($parts[0] -in 'affine_points','affine_normals','ega_rotor','pga_motor','cga_similarity') {
        $bytes = 24
    }
    $times = @($samples.Values | ForEach-Object { $_.real_time / [Math]::Max(1L,$count) } | Sort-Object)
    # Linear interpolation of the ordered samples at p*(n-1).
    $quartiles = foreach ($p in 0.25,0.5,0.75) {
        $pos = $p * ($times.Count - 1)
        $lo = [int][Math]::Floor($pos)
        $hi = [int][Math]::Ceiling($pos)
        $times[$lo] + ($pos - $lo) * ($times[$hi] - $times[$lo])
    }
    [pscustomobject]@{
        name=$name; n=$count; unit=if($count){'ns/item'}else{'ns/call'}
        q1=$quartiles[0]; median=$quartiles[1]; q3=$quartiles[2]
        medianNsPerCall=$quartiles[1]*[Math]::Max(1L,$count)
        usefulGBps=if ($count -and $bytes) { $bytes/$quartiles[1] }
    }
}
