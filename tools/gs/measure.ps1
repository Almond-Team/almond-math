#Requires -Version 7.2
[CmdletBinding()]
param([string]$Output='build/gs/measure',[switch]$SkipBuild)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    [void][IO.Directory]::CreateDirectory($Output)
    $dir='build/almond/xmake/profile-release-benchmarks/artifacts/bin'
    if (!$SkipBuild) {
        foreach ($target in 'google','catch2') {
            almond build project --target "almond-math-$target-benchmarks" --profile release-benchmarks --offline --format json > "$Output/$target-build.json"
            if ($LASTEXITCODE) {throw "Assembly failed for $target"}
        }
    }
    & "$dir/almond-math-google-benchmarks.exe" '--benchmark_filter=^GS_' --benchmark_min_time=0.05s --benchmark_repetitions=5 "--benchmark_out=$Output/google.json" --benchmark_out_format=json > "$Output/google.txt"
    if ($LASTEXITCODE) {throw 'Google Benchmark failed'}
    & "$dir/almond-math-catch2-benchmarks.exe" '[gs]' --benchmark-samples 30 --benchmark-resamples 2000 --rng-seed 18259 --reporter xml --out "$Output/catch.xml"
    if ($LASTEXITCODE) {throw 'Catch2 Benchmark failed'}
    [xml]$catchReport=Get-Content -Raw "$Output/catch.xml"
    $google=Get-Content -Raw "$Output/google.json" | ConvertFrom-Json
    $runs=@($google.benchmarks | Where-Object run_type -eq 'iteration')
    $other=@($catchReport.Catch2TestRun.TestCase.BenchmarkResults)
    if ($runs.Count -ne 120 -or $other.Count -ne 24 -or $catchReport.Catch2TestRun.OverallResults.successes -ne 25) {throw 'Incomplete benchmark set'}
    $data=foreach ($record in $other) {
        $id=$record.name
        $rows=@($runs | Where-Object run_name -eq $id | Sort-Object repetition_index)
        if ($rows.Count -ne 5 -or $rows.error_occurred -contains $true -or ($rows.checksum | Sort-Object -Unique).Count -ne 1 -or $rows.time_unit -ne 'ns') {throw "Mismatch $id"}
        foreach ($row in $rows) {
            if ($null -eq $row.checksum -or $null -eq $row.max_abs -or $row.iterations -lt 1) {throw "Invalid $id"}
            $fmt=[Globalization.CultureInfo]::InvariantCulture
            [pscustomobject]@{name=$id;repeat=$row.repetition_index;iterations=$row.iterations
                wall_ns=$row.real_time.ToString('R',$fmt);cpu_ns=$row.cpu_time.ToString('R',$fmt)
                checksum=$row.checksum.ToString('R',$fmt);max_abs=$row.max_abs.ToString('R',$fmt)}
        }
    }
    if (($data.name | Sort-Object -Unique).Count -ne 24) {throw 'Duplicate or missing case'}
    $data | Export-Csv "$Output/operations.csv"
    $catchReport.Save((Join-Path (Resolve-Path $Output) 'operations.xml'))
    $sources=foreach($path in 'benchmarks/gs/operations.hpp','benchmarks/gs/activation_google.cpp','benchmarks/gs/activation_catch2.cpp','include/almond/math/gs/*.hpp','include/almond/math/probability/gaussian*.hpp','include/almond/math/spectral/sh/temporal.hpp'){
        foreach($file in Get-ChildItem $path){
            [pscustomobject]@{file=(Resolve-Path $file.FullName -Relative);sha256=(Get-FileHash $file.FullName).Hash}
        }
    }
    [pscustomobject]@{date=$google.context.date;cpu=$env:PROCESSOR_IDENTIFIER;google=$google.context.library_version;catch=$catchReport.Catch2TestRun.'catch2-version';sources=$sources} | ConvertTo-Json -Depth 4 | Set-Content "$Output/operations.json"
    Write-Output 'Passed 24 paired GS workloads'
} finally {Pop-Location}
