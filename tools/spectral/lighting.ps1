#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile='release-benchmarks',[switch]$ReportOnly)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/$Profile").FullName
$config=Get-Content "$PSScriptRoot/lighting.json" -Raw | ConvertFrom-Json
if (!$ReportOnly) {
    $bin="$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-google-benchmarks.exe"
    & $bin '--benchmark_filter=^lighting/' --benchmark_min_time=0.005s --benchmark_repetitions=15 --benchmark_out_format=json "--benchmark_out=$dir/lighting.json" *> "$dir/lighting.log"
    if ($LASTEXITCODE) {throw "Benchmark failed, see $dir/lighting.log"}
}
$rows=@((Get-Content "$dir/lighting.json" -Raw | ConvertFrom-Json).benchmarks | Where-Object run_type -eq iteration)
$data=foreach ($method in $config.methods) {
    foreach ($n in $config.budgets) {
        $key="lighting/$method/$n/real_time"
        $tests=@($rows | Where-Object name -ceq $key)
        if ($tests.Count -ne 15 -or @($tests.repetition_index | Sort-Object -Unique).Count -ne 15) {throw "Missing or duplicate $key"}
        $reps=if ($method -eq 'qmc') {1} else {$config.replicates}
        foreach ($t in $tests) {
            if ($t.skipped -or $t.error_occurred -or $t.seed -ne $config.seed -or $t.repeats -ne $reps -or $t.calls -ne $n -or
                $t.real_time -le 0 -or $t.time_unit -ne 'ns' -or ![double]::IsFinite($t.real_time) -or $t.workspace_allocations -ne 0) {
                throw "Invalid benchmark $key"
            }
            $sum=0.; $squares=0.
            for ($r=0;$r -lt $reps;$r++) {
                $value=$t."estimate_$r"
                if ($null -eq $value -or ![double]::IsFinite($value) -or $value -ne $tests[0]."estimate_$r") {throw "Invalid $key replicate $r"}
                $err=$value-2*[math]::PI
                $sum+=$err
                $squares+=$err*$err
            }
            $rmse=[math]::Sqrt($squares/$reps)
            if ([math]::Abs($rmse-$t.rmse) -gt 1e-12) {throw "RMSE mismatch $key"}
        }
        if ($method -in 'mc','mis') {
            $width=if ($method -eq 'mc') {9*[math]::PI} else {18*[math]::PI}
            $limit=$width*[math]::Sqrt([math]::Log(4*$config.budgets.Count/$config.familyAlpha)/(2*$n*$reps))
            if ([math]::Abs($sum/$reps) -gt $limit) {throw "Bias outside simultaneous control $key"}
        }
        $ns=$tests.real_time | Sort-Object
        [pscustomobject]@{method=$method; n=$n; units=$t.units; repeats=$reps; meanError=$sum/$reps; rmse=$rmse;
            q1_ns=[math]::Round($ns[3]);median_ns=[math]::Round($ns[7]);q3_ns=[math]::Round($ns[11]);
            first_ns=[math]::Round(($tests.first_ns|Sort-Object)[7]);target=($rmse -le $config.targetRmse)}
    }
}
if ($rows.Count -ne $data.Count*15) {throw 'Unexpected benchmark records'}
$data|Select-Object method,n,units,repeats,@{n='meanError';e={$_.meanError.ToString('G17',[cultureinfo]::InvariantCulture)}},
    @{n='rmse';e={$_.rmse.ToString('G17',[cultureinfo]::InvariantCulture)}},q1_ns,median_ns,q3_ns,first_ns,target |
    Export-Csv "$dir/lighting.csv"
$data|Where-Object n -eq 4096|Format-Table
foreach ($method in $config.methods) {
    $hit=$data|Where-Object {$_.method -eq $method -and $_.target}|Select-Object -First 1
    if ($hit) {"$method n=$($hit.n) median_ns=$($hit.median_ns) RMSE=$($hit.rmse)"} else {"$method exhausted"}
}
