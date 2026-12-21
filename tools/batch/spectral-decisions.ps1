#Requires -Version 7.2
[CmdletBinding()]
param([string]$Evidence, [switch]$Test)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$timing = (Get-Content "$PSScriptRoot/../spectral/controls.json" -Raw | ConvertFrom-Json).timing
if (!$Evidence) { $Evidence = "$root/build/spectral/batch/evidence.json" }

function Test-Improvement($Baseline, $Candidate) {
    foreach ($row in $Baseline,$Candidate) {
        foreach ($value in $row.q1,$row.median,$row.q3) {
            if (![double]::IsFinite($value) -or $value -le 0) {throw 'Invalid timing'}
        }
        if ($row.q1 -gt $row.median -or $row.median -gt $row.q3) {throw 'Unordered quartiles'}
    }
    return $Candidate.q3 -lt $Baseline.q1 -and $Candidate.median -lt (1-$timing.minGain)*$Baseline.median
}
if ($Test) {
    $base = @{q1=98;median=100;q3=103}
    if (Test-Improvement $base @{q1=80;median=90;q3=101}) {throw 'Overlapping intervals passed'}
    if (Test-Improvement $base @{q1=94;median=95;q3=96}) {throw 'Boundary gain passed'}
    if (!(Test-Improvement $base @{q1=89;median=90;q3=91})) {throw 'Clear win rejected'}
    Write-Output 'Noise and threshold controls passed'
    return
}
$builds = Get-Content -LiteralPath $Evidence -Raw | ConvertFrom-Json
if ($builds.Count -ne 2 -or (Compare-Object @('cl','clang-cl') @($builds.compiler))) {throw 'Both compilers required'}
$tables = foreach ($build in $builds) {
    if (!$build.scalarVerified -or !$build.vectorized -or !$build.packedMath) {throw 'Unqualified code generation'}
    if ($build.runs.Count -ne $timing.series -or ($build.runs | Sort-Object -Unique).Count -ne $timing.series) {
        throw 'Independent series required'
    }
    $identity = $null
    foreach ($run in $build.runs) {
        $meta = Get-Content -LiteralPath "$run/environment.json" -Raw | ConvertFrom-Json
        $current = $meta | Select-Object cpu,processor,sha256,profile,revision,argv | ConvertTo-Json -Compress
        if (($identity -and $identity -cne $current) -or $meta.build.compiler -cne $build.compiler) {throw 'Changed conditions'}
        $identity = $current
        $table = @{}
        # Google Benchmark omits optional error and skip fields on success.
        $summary = & {
            Set-StrictMode -Off
            & "$PSScriptRoot/report.ps1" "$run/raw.json" "$run/cases.txt" $timing.repetitions
        }
        foreach ($item in $summary) {
            $table.Add($item.name, $item)
        }
        if ($table.Count -ne $build.cases) {throw 'Incomplete measurement matrix'}
        $table
    }
}
foreach ($n in 257,65536) {
    foreach ($k in $timing.reuse) {
        $stem = "lab/chain/f32/strict/k$k"
        $votes = foreach ($table in $tables) {
            $a = $table["$stem/aos/$n/real_time"]
            $b = $table["$stem/pack/$n/real_time"]
            if (!$a -or !$b -or $a.unit -ne $b.unit) {throw 'Unmatched cases'}
            Test-Improvement $a $b
        }
        [pscustomobject]@{count=$n; passes=$k; wins=@($votes -eq $true).Count; eligible=($votes -notcontains $false)}
    }
}
