#Requires -Version 7.2
[CmdletBinding()]
param([string]$DebugReport,[string]$ReleaseReport,[switch]$CpuOnly)
$ErrorActionPreference='Stop'
[System.Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir="$root/build/spectral"
$cpu="$dir/release-benchmarks"
$manifest=Get-Content "$PSScriptRoot/qualification.json" -Raw | ConvertFrom-Json -AsHashtable
if($manifest.schema -ne 1){throw 'Unknown qualification manifest'}
$receipts=[ordered]@{}
function Test-GoogleRows([string]$Id,[string]$File,[string[]]$Names,[int]$Reps){
    $rows=@((Get-Content $File -Raw|ConvertFrom-Json).benchmarks | Where-Object run_type -eq iteration)
    $found=$rows|Group-Object name -AsHashTable -AsString -CaseSensitive
    if($found.Count -ne $Names.Count -or $rows.Count -ne $Reps*$Names.Count -or ($Names|Sort-Object -Unique).Count -ne $Names.Count){
        throw "Unexpected groups $Id ($($found.Count)/$($Names.Count))"
    }
    foreach($name in $Names){
        $run=@($found[$name])
        if($run.Count -ne $Reps -or (@($run.repetition_index|Sort-Object) -join ',') -ne ((0..($Reps-1)) -join ',')){
            throw "Incomplete $Id $name"
        }
        foreach($sample in $run){
            if($sample.error_occurred -or $sample.skipped -or $sample.time_unit -ne 'ns' -or
                !([double]$sample.real_time -gt 0) -or ![double]::IsFinite($sample.real_time)){throw "Failed $Id $name"}
        }
    }
    $receipts[$Id]=[ordered]@{groups=$Names.Count;repetitions=$Reps;hash=(Get-FileHash $File).Hash}
}
function Test-CatchRows([string]$File,[string[]]$Names,[int]$Samples) {
    $lines=Get-Content $File
    if(!($lines -match '^All tests passed')){throw "Failed Catch2 $File"}
    foreach($name in $Names){
        if(@($lines -cmatch ("^"+[regex]::Escape($name)+"\s+$Samples\s+\d+\s+")).Count -ne 1){throw "Missing Catch2 $name"}
    }
}
foreach($entry in $manifest.google.GetEnumerator()){
    $suite=$entry.Key
    $prefix=if($suite -eq 'google'){'spectral'}else{$suite}
    $names=@($entry.Value | ForEach-Object {"$prefix/$_/manual_time"})
    if ($suite -in $manifest.repeated) {
        foreach($run in 1,2){Test-GoogleRows "$suite/$run" "$cpu/$suite/$run.json" $names 15}
    }else{
        $n=if($suite -eq 'google'){1}else{15}
        Test-GoogleRows $suite "$cpu/$suite.json" $names $n
    }
}
foreach($t in $manifest.tangents){Test-GoogleRows "tangents/$t" "$cpu/tangents/$($t.Replace('/','-')).json" @("tangents/$t") 5}
Test-GoogleRows 'tangents/kernels' "$cpu/tangents/kernels.json" @($manifest.tangentKernels | ForEach-Object {"tangents/$_"}) 9
$lighting=Get-Content "$PSScriptRoot/lighting.json" -Raw|ConvertFrom-Json
$names=foreach($method in $lighting.methods){foreach($n in $lighting.budgets){"lighting/$method/$n/real_time"}}
Test-GoogleRows lighting "$cpu/lighting.json" $names 15
$null=& "$PSScriptRoot/lighting.ps1" -ReportOnly
$null=& "$PSScriptRoot/fft-phases.ps1" -ReadOnly
$cases=foreach($family in $manifest.fourier){foreach($phase in 'direct','repeat','total'){"$family $phase"}}
Test-CatchRows "$cpu/fourier/catch.log" $cases 15
Test-CatchRows "$cpu/catch2.log" ($manifest.google.google -replace '/',' ') 5
foreach($run in 1,2){
    $receipts["fourier/$run"]=[ordered]@{groups=472;repetitions=15;hash=(Get-FileHash "$cpu/fourier/$run.json").Hash}
}
foreach($suite in 'spectral-batch','spectral-streams'){
    $file=if($suite -eq 'spectral-batch'){'evidence'}else{'streams'}
    $records=Get-Content "$dir/batch/$file.json" -Raw|ConvertFrom-Json
    if(($records.compiler|Sort-Object) -join ',' -ne 'cl,clang-cl'){throw "Missing compiler $suite"}
    foreach($r in $records){
        if($r.runs.Count -ne 2){throw "Missing $suite series"}
        foreach($i in 0,1){
            $run=$r.runs[$i]
            $names=Get-Content "$run/cases.txt"
            if($names.Count -ne $manifest.cpu[$suite]){throw "Unexpected cases $suite"}
            Test-GoogleRows "$suite/$($r.compiler)/$i" "$run/raw.json" $names 15
        }
    }
}
foreach($suite in 'fft-batch','field-batch'){
    $names=if($suite -eq 'fft-batch'){
        foreach($path in 'public','scalar','adjacent','independent','sse2','avx2','direct','tiled','packed'){
            foreach($n in 1,3,4,5,7,8,9,31,32,33,255,256,257){
                foreach($stride in 1,3){foreach($r in 1,2,4,8){
                    if($n -in 33,256 -or ($stride -eq 1 -and $r -eq 1)){"fft/$path/64/$n/$stride/$r/real_time"}
                }}
            }
            foreach($stride in 1,3){"fft/$path/1024/65/$stride/1/real_time"}
        }
    }else{
        foreach($op in 'sh','psh','lifting','markov','mean'){foreach($path in 'public','scalar','cpp','packed'){
            foreach($n in 1,7,8,9,65,257,4096){foreach($stride in 1,3){foreach($r in 1,4){
                if($n -in 65,4096 -or ($stride -eq 1 -and $r -eq 1)){"field/$op/$path/$n/$stride/$r/real_time"}
            }}}
        }}
    }
    if($names.Count -ne $manifest.cpu[$suite]){throw "Unexpected $suite count"}
    foreach($cc in 'cl','clang-cl'){foreach($i in 1,2){
        Test-GoogleRows "$suite/$cc/$i" "$dir/$suite/$cc/$i.json" $names 15
    }}
}
$groups=($receipts.Values.groups|Measure-Object -Sum).Sum
"Verified $groups Google groups, $($cases.Count+8) Catch2 rows"
if($CpuOnly){return}
$report=[ordered]@{manifest=(Get-FileHash "$PSScriptRoot/qualification.json").Hash;googleGroups=$groups;google=$receipts
    catch2=@{controls=8;fft=$cases.Count;hashes=@((Get-FileHash "$cpu/catch2.log","$cpu/fourier/catch.log").Hash)}
    hardware=@{};timings=@{}}
foreach($profile in 'debug-gpu','release-gpu'){
    $path=if($profile -eq 'debug-gpu'){$DebugReport}else{$ReleaseReport}
    $r=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json -AsHashtable
    $exe="$root/build/almond/xmake/profile-$profile/artifacts/bin/almond-math-gpu-tests.exe"
    if($r.profile -ne $profile -or $r.result -ne 'hardware' -or $r.failures.Count -or !$r.device -or $r.executable -ne (Get-FileHash $exe).Hash -or
       $r.manifest -ne (Get-FileHash "$($r.package)/manifest.json").Hash -or @($r.unavailable -notmatch '^fp32-observation.*strict-fma=unavailable').Count){
        throw "Incomplete or stale $profile"
    }
    $lines=Get-Content $r.log
    $sent=@($lines -match '^dispatch\s' |ForEach-Object {$_.Split("`t")[1]})
    foreach($section in $manifest.gpu.Keys){
        if(!$r.coverage[$section].complete){throw "Missing $section"}
        foreach($kind in 'source','ir'){foreach($name in $manifest.gpu[$section]){
            $shader="precise-column/$kind/$name.spv"
            if($shader -cnotin $sent -or $r.programs[$shader] -ne (Get-FileHash "$($r.package)/$shader").Hash){
                throw "Missing $profile/$shader"
            }
        }}
    }
    $diff=& "$root/tools/gpu/check-camera-diff.ps1" -Lines $lines -Programs $r.programs -Package $r.package
    if ($diff.records -ne 12452){throw 'Missing camera cases'}
    $report.hardware[$profile]=[ordered]@{device=$r.device;cases=$r.cases;camera=$diff;binary=$r.executable
        manifest=$r.manifest;log=(Get-FileHash $r.log).Hash;observations=$r.unavailable}
}
foreach($group in $manifest.timings.Keys){
    $log=Get-Content "$dir/release-gpu/$group.log"
    if ($log[-1] -cne "completed`t$group" -or $r.device -cnotin $log){throw "Missing $group device timing"}
    $tag=if($group -eq 'sh'){'sh'}else{'cov'}
    foreach($kind in 'source','ir'){foreach($op in $manifest.timings[$group]){
        $set=@($log -cmatch "^$tag-time`t$kind`t$op`t" |ForEach-Object {$_.Split("`t")[3]})
        if(($set -join ',') -ne ((0..16) -join ',')){throw "Missing $kind/$op timing"}
    }}
    $report.timings[$group]=(Get-FileHash "$dir/release-gpu/$group.log").Hash
}
& "$PSScriptRoot/measure-fft.ps1" -Package $r.package -ReadOnlyLogs -Test
$fft=Get-Content "$dir/fft-gpu.json" -Raw|ConvertFrom-Json
$table=Import-Csv "$dir/fft-gpu.csv"
$controls=Import-Csv "$dir/fft-controls.csv"
$target=$manifest.deviceFft
if($fft.uuid -ne $r.device.Split("`t")[1] -or $table.Count -ne $target.series -or
   @($table | Where-Object backend -eq vkfft).Count -ne $target.pairs -or $controls.Count -ne ($target.controls+$target.extras)){
    throw 'Device FFT audit incomplete'
}
$report.fft=[ordered]@{receipt=(Get-FileHash "$dir/fft-gpu.json").Hash;series=$table.Count;controls=$controls.Count;sharedInputs=$target.pairs}
$report|ConvertTo-Json -Depth 7|Set-Content "$dir/qualification.json"
"Verified both hardware profiles, Slang source and IR, timings and VkFFT"
