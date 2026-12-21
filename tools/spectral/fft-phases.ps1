#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile='release-benchmarks',[switch]$ReadOnly)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$bin="$root/build/almond/xmake/profile-$Profile/artifacts/bin"
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/$Profile/fourier").FullName
$protocol=(Get-Content "$PSScriptRoot/controls.json" -Raw|ConvertFrom-Json).timing
$lengths=4,8,16,32,64,127,256,512
$families='c2c','r2c','c2r','dct1','dct2','dct3','roots','lobatto','fit-roots','fit-lobatto','linear','cyclic','correlation'
if(!$ReadOnly){
    & "$bin/almond-math-catch2-benchmarks.exe" '[fft-phases]' --benchmark-samples 15 --benchmark-resamples 1000 --benchmark-warmup-time 10 *> "$dir/catch.log"
    if($LASTEXITCODE){throw "Check $dir/catch.log"}
}
$summary=foreach($series in 1..$protocol.series){
    if(!$ReadOnly){
        & "$bin/almond-math-google-benchmarks.exe" '--benchmark_filter=^fourier/' --benchmark_min_time=0.001s --benchmark_enable_random_interleaving=true "--benchmark_repetitions=$($protocol.repetitions)" --benchmark_out_format=json "--benchmark_out=$dir/$series.json" *> "$dir/$series.log"
        if($LASTEXITCODE){throw "Check $dir/$series.log"}
    }
    $runs=@((Get-Content "$dir/$series.json" -Raw|ConvertFrom-Json).benchmarks|Where-Object run_type -eq iteration)
    $matrix=$runs|Group-Object name -AsHashTable -AsString
    if($matrix.Count -ne 472){throw "Incomplete FFT matrix $($matrix.Count)"}
    foreach($name in $families){
        $phases=if($name -like 'fit-*'){'direct','total'}else{'direct','prepare','first','repeat','total'}
        foreach($n in $lengths){
            foreach($phase in $phases){
                $key="fourier/$name/$phase/$n/manual_time"
                $rows=$matrix[$key]
                if($rows.Count -ne $protocol.repetitions -or @($rows.repetition_index|Sort-Object -Unique).Count -ne $protocol.repetitions){throw "Sample count $key"}
                foreach($r in $rows){
                    if($r.error_occurred -or $r.skipped -or $r.time_unit -ne 'ns' -or !($r.real_time -gt 0) -or $null -eq $r.max_error -or $r.max_error -ge 1e-9 -or
                        ($phase -in 'first','repeat' -and $r.pmr_calls -ne 0)){throw "Invalid output $key"}
                }
                $times=$rows.real_time|Sort-Object
                [pscustomobject]@{series=$series;family=$name;n=$n;phase=$phase;q1=[math]::Round($times[3]);median=[math]::Round($times[7]);q3=[math]::Round($times[11]);
                    max_error=$r.max_error.ToString('G8',[Globalization.CultureInfo]::InvariantCulture);scratch=$r.workspace_bytes;peak=$r.plan_peak_bytes;allocations=$r.pmr_calls}
            }
        }
    }
}
$summary|Export-Csv "$dir/summary.csv"
$map=$summary|Group-Object family,n,phase -AsHashTable -AsString
foreach($name in $families){
    foreach($phase in 'repeat','total'){
        $wins=foreach($n in $lengths){
            $base=$map["$name, $n, direct"]
            $test=$map["$name, $n, $phase"]
            if($test.Count -ne 2){continue}
            $win=$true
            for($i=0;$i -lt 2;$i++){
                if($test[$i].q3 -ge $base[$i].q1 -or $test[$i].median -ge (1-$protocol.minGain)*$base[$i].median){$win=$false}
            }
            if($win){$n}
        }
        "$name $phase $($wins -join ',')"
    }
}
