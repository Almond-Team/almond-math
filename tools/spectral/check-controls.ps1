#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Report)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$manifest = Get-Content -LiteralPath "$PSScriptRoot/controls.json" -Raw | ConvertFrom-Json -AsHashtable
$result = Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json -AsHashtable

function Assert-Number($Value, [string]$Field) {
    if (($Value -isnot [long] -and $Value -isnot [double] -and $Value -isnot [int]) -or ![double]::IsFinite($Value)) {
        throw "$Field requires a finite number"
    }
}

foreach ($key in 'schema','seed','independentReplicates','samplesPerReplicate') {
    Assert-Number $result[$key] $key
    if ($result[$key] -ne $manifest[$key]) { throw "Mismatch in $key" }
}
if ($result.protocol -cne $manifest.protocol) { throw 'Protocol mismatch' }
$pending = [Collections.Generic.Dictionary[string, object]]::new([StringComparer]::Ordinal)
foreach ($case in $manifest.cases) { $pending.Add($case.id, $case) }
$tests = @($manifest.cases | Where-Object rule -eq 'bernoulli').Count
$total = $manifest.independentReplicates * $manifest.samplesPerReplicate
# Two-sided Hoeffding bound with Bonferroni correction across the registered proportions.
$bound = [Math]::Sqrt([Math]::Log(2 * $tests / $manifest.familyAlpha) / (2 * $total))
foreach ($row in $result.rows) {
    if (!$pending.ContainsKey($row.id)) { throw "Unexpected or duplicate case $($row.id)" }
    $expected = $pending[$row.id]
    [void]$pending.Remove($row.id)
    if ($row.rule -cne $expected.rule) { throw "Precision mismatch for $($row.id)" }
    if ($row.rule -eq 'bernoulli') {
        if ($row.counts.Count -ne $manifest.independentReplicates) { throw "Missing replicate for $($row.id)" }
        $sum = 0
        foreach ($count in $row.counts) {
            Assert-Number $count $row.id
            if ($count -lt 0 -or $count -gt $manifest.samplesPerReplicate -or [Math]::Truncate($count) -ne $count) {
                throw "Invalid count for $($row.id)"
            }
            $sum += $count
        }
        $actual = $sum / $total
        $tol = $bound
    } else {
        $actual = $row.value
        Assert-Number $actual $row.id
        $limits = $manifest.profiles[$row.rule]
        $tol = $limits.atol + $limits.rtol * [Math]::Max([Math]::Abs([double]$actual), [Math]::Abs([double]$expected.expected))
    }
    if ([Math]::Abs([double]$actual - $expected.expected) -gt $tol) {
        throw "Outside tolerance for $($row.id)"
    }
}
if ($pending.Count) { throw "Missing cases $($pending.Keys -join ', ')" }
Write-Output "Validated $($manifest.cases.Count) controls in $Report"
