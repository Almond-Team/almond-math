#Requires -Version 7.2
[CmdletBinding()]
param([switch]$Measure,[string]$Output='build/numerical/measurements.csv')
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    $out='build/numerical'
    [void][IO.Directory]::CreateDirectory((Join-Path (Get-Location) $out))
    $profile='release-numerical-compare'
    $groups=[ordered]@{
        'control'=@('^numerical_cost_control',1)
        'compact-full'=@('^compact/',16)
        'precision-full'=@('^precision/',12)
        'interval-full'=@('^enclosures/',2)
        'orient'=@('^orientation',10)
        'poly'=@('^polynomial_cost',20)
        'approx2'=@('^approximation_cost',6)
        'exact'=@('^(exact_isolate|exact_count|distortion_inverse)',10)
        'interp'=@('^interpolation_cost',6)
        'quad'=@('^quadrature_cost',5)
        'ode'=@('^ode_cost',2)
        'tile'=@('^batch_polynomial',12)
    }
    function Build-MeasurementTarget([string]$Name,[string]$BuildProfile,[string[]]$Options) {
        $build=almond build project --offline --format json --profile $BuildProfile --target $Name @Options
        if ($LASTEXITCODE) {throw "Build failed $Name $BuildProfile"}
        $dir=Split-Path ($build | ConvertFrom-Json).conan.graph
        return "$dir/artifacts/bin/$Name.exe"
    }
    if ($Measure) {
        $google='almond-math-google-benchmarks'
        $default=Build-MeasurementTarget $google $profile
        $special=@{
            orient=Build-MeasurementTarget $google $profile @('--option','predicate_compare=true')
            'compact-full'=Build-MeasurementTarget $google 'release-benchmarks' @('--option','compact_compare=true')
        }
        $catch=Build-MeasurementTarget 'almond-math-catch2-benchmarks' 'release-benchmarks'
        & $catch '[numerical-cost]' --benchmark-samples 50 --benchmark-resamples 10000 --reporter xml --out "$out/control.xml"
        if ($LASTEXITCODE) {throw "Catch2 control failed"}
    }
    $rows=foreach($key in $groups.Keys){
        $filter,$count=$groups[$key]
        $file="$out/$key.json"
        if ($Measure) {
            $exe=if($special[$key]){$special[$key]}else{$default}
            $reps=if($key -in 'compact-full','approx2'){7}else{5}
            $time=if($key -eq 'compact-full'){'0.15s'}else{'0.1s'}
            & $exe "--benchmark_filter=$filter" "--benchmark_min_time=$time" "--benchmark_repetitions=$reps" --benchmark_enable_random_interleaving=true "--benchmark_out=$file" --benchmark_out_format=json | Out-Host
            if ($LASTEXITCODE) {throw "Measurement failed $key"}
        }
        $run=Get-Content $file -Raw | ConvertFrom-Json
        $base=Split-Path (Split-Path (Split-Path (Split-Path $run.context.executable))) -Leaf
        if ($base -notmatch '^profile-release-(benchmarks|numerical-compare)(-options-[0-9a-f]+)?$') {
            throw "Unexpected benchmark profile $base"
        }
        $runner="build/almond/xmake/$base/artifacts/bin/almond-math-google-benchmarks.exe"
        $listed=@(& $runner "--benchmark_filter=$filter" --benchmark_list_tests=true)
        $medians=@($run.benchmarks | Where-Object aggregate_name -eq 'median' | Sort-Object run_name)
        if ($LASTEXITCODE -or $listed.Count -ne $count -or $medians.Count -ne $count -or
            (Compare-Object $listed $medians.run_name) -or ($run.benchmarks.error_occurred -contains $true)) {
            throw "Check failed for $key, expected $count variants"
        }
        foreach($m in $medians){
            $all=@($run.benchmarks | Where-Object run_name -eq $m.run_name)
            $cv=$all | Where-Object aggregate_name -eq 'cv'
            $samples=@($all | Where-Object run_type -eq 'iteration')
            if ($samples.Count -ne $m.repetitions -or $samples.Count -lt 5 -or !$cv -or $m.time_unit -ne 'ns') {
                throw "Missing distribution $($m.run_name)"
            }
            $counters=[ordered]@{}
            foreach($p in $m.psobject.Properties) {
                if($p.Name -notin 'name','family_index','per_family_instance_index','run_name','run_type','repetitions','threads','aggregate_name','aggregate_unit','iterations','real_time','cpu_time','time_unit'){
                    $counters[$p.Name]=$p.Value
                }
            }
            [pscustomobject]@{
                suite='Google Benchmark 1.10.0'; group=$key; variant=$m.run_name; samples=$m.repetitions
                cpuMedianNs=$m.cpu_time; cpuCV=$cv.cpu_time; wallMedianNs=$m.real_time; wallCV=$cv.real_time
                meanNs=$null; stddevNs=$null; counters=($counters | ConvertTo-Json -Compress)
            }
        }
    }
    $xml=([xml](Get-Content "$out/control.xml" -Raw)).Catch2TestRun
    $control=$xml.TestCase.BenchmarkResults
    if($xml.'catch2-version' -ne '3.16.1' -or $xml.TestCase.OverallResult.success -ne 'true' -or
        $control.name -ne 'Squared norm' -or [int]$control.samples -lt 50) {throw 'Incomplete Catch2 control'}
    $rows += [pscustomobject]@{
        suite='Catch2 3.16.1'; group='control'; variant=$control.name; samples=$control.samples
        cpuMedianNs=$null; cpuCV=$null; wallMedianNs=$null; wallCV=$null
        meanNs=$control.mean.value; stddevNs=$control.standardDeviation.value; counters=$null
    }
    $rows | Export-Csv -Path $Output
    Write-Output "Validated $($rows.Count) results in $Output"
} finally { Pop-Location }
