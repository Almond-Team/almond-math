#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string[]]$Runs, [string]$Baseline='cpp', [string]$Candidate='sse2')
$ErrorActionPreference='Stop'
if ($Runs.Count -lt 2 -or $Baseline -eq $Candidate) {throw 'Two independent runs and distinct candidates required'}
$tables = foreach ($dir in $Runs) {
    $metadata=Get-Content "$dir/environment.json" -Raw | ConvertFrom-Json
    $identity=($metadata | Select-Object cpu,processor,sha256,profile,revision | ConvertTo-Json -Compress)
    if ($previous -and $previous -cne $identity) { throw 'Incompatible machine or build' }
    $previous=$identity
    $table=@{}
    foreach ($row in (Get-Content "$dir/summary.json" -Raw | ConvertFrom-Json)) {
        if ($table.ContainsKey($row.name)) { throw 'Duplicate result' }
        $table[$row.name]=$row
    }
    $table
}
if (@($Runs | ForEach-Object { (Resolve-Path $_).Path } | Sort-Object -Unique).Count -ne $Runs.Count) {throw 'Repeated run'}
$keys=@($tables | ForEach-Object { $_.Keys } | Where-Object { $_.StartsWith('lab/') -and $_.Split('/')[5] -eq $Candidate } | Sort-Object -Unique)
if (!$keys.Count) {throw 'No candidate'}
foreach ($key in $keys) {
    $parts=$key.Split('/')
    $parts[5]=$Baseline
    $base=$parts -join '/'
    $wins=$losses=0
    $speedups=foreach ($table in $tables) {
        $a=$table[$base]
        $b=$table[$key]
        if (!$a -or !$b -or $a.unit -ne $b.unit) {throw "Missing comparable pair $key / $base"}
        if ($b.q3 -lt $a.q1) { $wins++ }
        if ($a.q3 -lt $b.q1) { $losses++ }
        $a.median/$b.median
    }
    [pscustomobject]@{name=$key; baseline=$base; speedups=$speedups
        verdict=if ($wins -eq $Runs.Count) {'faster'} elseif ($losses -eq $Runs.Count) {'slower'} else {'inconclusive'}}
}
