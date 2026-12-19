#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string[]]$Runs)
$ErrorActionPreference='Stop'
if ($Runs.Count -lt 2 -or @($Runs | ForEach-Object { (Resolve-Path $_).Path } | Sort-Object -Unique).Count -ne $Runs.Count) {
    throw 'Distinct independent runs required'
}
$cases=& "$PSScriptRoot/matrix.ps1" -ListOnly
$tables=foreach ($dir in $Runs) {
    $meta=Get-Content "$dir/environment.json" -Raw | ConvertFrom-Json
    $identity=($meta | Select-Object cpu,processor,sha256,profile,revision,argv | ConvertTo-Json -Compress)
    if ($previous -and $previous -cne $identity) {throw 'Incompatible comparisons'}
    $previous=$identity
    $table=@{}
    foreach ($row in (Get-Content "$dir/summary.json" -Raw | ConvertFrom-Json)) {
        if ($table.ContainsKey($row.name)) {throw "Duplicate result $($row.name)"}
        $table[$row.name]=$row
    }
    if (Compare-Object $cases @($table.Keys)) {throw "Incomplete qualification matrix $dir"}
    $table
}
foreach ($key in $cases) {
    $parts=$key.Split('/')
    if ($parts[5] -notin 'highway','xsimd','hwy128','hwy256','xsimd128','xsimd256','avx2','sse2') {continue}
    $own=switch -Regex ($parts[5]) {
        '128$' {'sse2'}
        '256$' {'avx2'}
        '^(avx2|sse2)$' {'cpp'}
        default {'cpp','sse2','avx2'}
    }
    $bases=@(foreach ($path in $own) {
        $base=$key.Split('/')
        $base[5]=$path
        $candidate=$base -join '/'
        if ($tables[0].ContainsKey($candidate)) {$candidate}
    })
    if (!$bases.Count) {continue}
    $wins=$losses=0
    $best=@()
    $ratios=foreach ($table in $tables) {
        $b=$table[$key]
        $a=$bases | ForEach-Object {$table[$_]} | Sort-Object median | Select-Object -First 1
        if ($a.unit -ne $b.unit) {throw "Incompatible units $key"}
        $best+=$a.name.Split('/')[5]
        if ($b.q3 -lt $a.q1) {$wins++}
        if ($a.q3 -lt $b.q1) {$losses++}
        ($a.median/$b.median).ToString('F3',[Globalization.CultureInfo]::InvariantCulture)
    }
    [pscustomobject]@{
        name=$key;against=$best -join '/';speedups=$ratios -join '/'
        verdict=if ($wins -eq $Runs.Count) {'faster'} elseif ($losses -eq $Runs.Count) {'slower'} else {'inconclusive'}
    }
}
