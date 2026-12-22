#Requires -Version 7.2
[CmdletBinding()]
param([string] $InputDirectory = 'build', [string] $Out = 'build/fractal-results')
$ErrorActionPreference = 'Stop'
$labels = 'direct','off','tiny','hot','palette','camera','angle','coefficient','version','resume','cold','copy'
$required = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
function Add-Series([string]$Name, [int]$N = 5) {
    for ($i=0; $i -lt $N; ++$i) {
        if (!$required.Add("$Name/$i")) { throw "Duplicate definition $Name" }
    }
}
function Test-Series([string]$Key, [double]$Duration) {
    if (!$required.Remove($Key) -or ![double]::IsFinite($Duration) -or $Duration -le 0) {
        throw "Unexpected or duplicate case, or invalid time $Key"
    }
}
foreach ($mode in 'prepare','advance','copy') { Add-Series "orbit_control/$mode/32" }
foreach ($mode in 'direct/0','record/0','finish/0','context/0','first/65536','invalidate/65536','warm/0','warm/1','warm/65536','copy/65536','ref/65536','aba/65536','extend/0') {
    Add-Series "orbit_graph/$mode/manual_time"
}
foreach ($mode in 'automatic','scalar','soa','masked','compact','strided','packed','pack_stride','threads','thread_stride') {
    foreach ($w in 0..2) {foreach ($n in 65,4097) {Add-Series "orbit_batch/$mode/$w/$n/real_time"}}
}
foreach ($mode in 'fixed','prepared','parsed','prepare','parse') {Add-Series "formula_cost/$mode/real_time"}
for ($i=0; $i -lt $labels.Count; ++$i) {
    Add-Series "paired/$i/real_time"
    Add-Series "catch/$($labels[$i])"
    Add-Series "heap/$($labels[$i])" 1
}
$cpu = (Get-Content -Raw "$InputDirectory/fractal-cpu.json"|ConvertFrom-Json).benchmarks | Where-Object run_type -eq 'iteration'
foreach ($row in $cpu) {
    if ($row.error_occurred -or $row.skipped -or $row.time_unit -cne 'ns' -or $row.iterations -lt 1) {throw "Invalid CPU case $($row.name)"}
    Test-Series "$($row.name)/$($row.repetition_index)" $row.real_time
    if ($row.name -match '^paired/(\d+)/' -and ($row.label -cne $labels[[int]$Matches[1]] -or
        $row.transitions -ne (16640,16640,16640,0,0,0,16640,16640,16640,12480,16640,0)[[int]$Matches[1]])) {throw "Paired result $($row.name)"}
    if ($row.name -match '^orbit_batch/\w+/(\d)/(\d+)/') {
        $n=[int]$Matches[2]
        $long=(0,$n,[math]::Ceiling($n/4))[[int]$Matches[1]]
        if ($row.transitions -ne 2*$n+126*$long) {throw "Orbit workload $($row.name)"}
    }
}
$catch = foreach ($i in 0..4) {
    [xml]$xml=Get-Content -Raw "$InputDirectory/fractal-catch-$i.xml"
    if ($xml.Catch2TestRun.OverallResults.failures -ne '0') {throw "Catch2 failures $i"}
    foreach ($r in $xml.Catch2TestRun.TestCase.BenchmarkResults) {
        Test-Series "catch/$($r.name)/$i" $r.mean.value
        if ($r.samples -ne '20' -or [int]$r.iterations -lt 1) {throw "Catch2 samples $i"}
        [pscustomobject]@{name=$r.name;run=$i;iterations=$r.iterations;samples=$r.samples;mean_ns=$r.mean.value;sd_ns=$r.standardDeviation.value}
    }
}
$heap=Import-Csv "$InputDirectory/fractal-allocations.csv"
foreach ($r in $heap) {
    Test-Series "heap/$($r.case)/0" 1
    if ([long]$r.retained -ne [long]$r.warm_live -or [long]$r.peak_live -lt [long]$r.retained) {throw "Heap $($r.case)"}
}

foreach ($kind in 'source','ir') {
    foreach ($case in 'flame/0','flame/1','axis/row','axis/column','spatial/0','spatial/3','orbit/0','orbit/1','orbit/2') {
        Add-Series "$kind/$case" 9
    }
}
$log = Get-Content "$InputDirectory/fractal-cost.tsv"
$device = @($log -cmatch '^device\s')
if ($log[-1] -cne "completed`tfractals" -or $device.Count -ne 1) {throw 'GPU measurement incomplete'}
$gpu = foreach ($line in $log -cmatch '-us\s') {
    $p=$line.Split("`t")
    $case=$p[0].Replace('-us','')
    $mode=$p[2]
    $key="$($p[1])/$case/$mode/$($p[3])"
    $offset=7
    $work=$p[4]
    $src=$p[5]
    $dst=$p[6]
    $cpuUs=$null
    $errorMax=$null
    $mass=$null
    switch ($case) {
        orbit {
            $offset=5
            $src=64+4097*128
            $dst=(33*4097+2)*4
            if ($work -ne (8194,524416,137344)[[int]$mode]) {throw "Orbit counts $key"}
        }
        spatial {
            $src=128*4097
            $dst=64*4097
            $cpuUs=$p[6]
            $work=$p[5]
            if ($p[4] -ne '4097' -or ($mode -eq '3' -and $work -ne '11779') -or ($mode -eq '0' -and $work -ne '0')) {throw "Ray counts $key"}
        }
        flame {
            $errorMax=[double]$p[14]
            $mass=$p[15]
            if ($work -ne '118813' -or $mass -ne '17860096' -or !($errorMax -ge 0 -and $errorMax -lt 8e-6)) {throw "Flame mismatch $key"}
        }
        axis {if ($work -ne '4097') {throw "Point count $key"}}
        default {throw "Unknown GPU case $case"}
    }
    Test-Series $key $p[$offset+6]
    foreach ($time in $p[$offset..($offset+5)]) {
        if (![double]::IsFinite([double]$time) -or [double]$time -lt 0) {throw "Timing $key"}
    }
    [pscustomobject]@{
        case=$case;kind=$p[1];mode=$mode;run=$p[3];work=$work;in_bytes=$src;out_bytes=$dst
        setup_us=$p[$offset];upload_us=$p[$offset+1];submit_us=$p[$offset+2];wait_us=$p[$offset+3]
        read_us=$p[$offset+4];exchange_us=$p[$offset+5];device_us=$p[$offset+6];cpu_us=$cpuUs;error_max=$errorMax;mass=$mass
    }
}

$clients=foreach ($name in 'explorer','formula_playground','multidimensional','flame_studio') {
    Add-Series "client/$name" 21
    $dir="$InputDirectory/fractal-clients/$name"
    $timings=Get-Content "$dir/timings.log"
    $tail=@($timings -match 'stale=')
    if ($tail.Count -ne 1 -or $tail[0] -notmatch 'stale=21 discarded=(\d+) cost_ms=([\d.]+)') {throw "Stale counts $name"}
    $discarded=$Matches[1]
    $cost=$Matches[2]
    $hash=(Get-FileHash "$dir/$name.ppm").Hash
    $parameters=(Get-FileHash "$dir/$name.txt").Hash
    foreach ($line in $timings -cmatch '^frame ') {
        $p=$line.Split(' ')
        Test-Series "client/$name/$($p[1])" $p[2]
        if ($p.Count -ne 6 -or !([double]$p[3] -ge [double]$p[2]) -or [double]$p[4] -le 0 -or [double]$p[5] -le 0) {throw "Client timing $name"}
        $last=$p[1] -eq '20'
        [pscustomobject]@{
            client=$name;run=$p[1];preview_ms=$p[2];full_ms=$p[3];compute_ms=$p[4];present_ms=$p[5]
            stale_total=if ($last) {21};discarded_total=if ($last) {$discarded};cost_ms_total=if ($last) {$cost}
            frame_sha256=if ($last) {$hash};parameters_sha256=if ($last) {$parameters}
        }
    }
}
if ($required.Count) {throw "Missing $($required.Count) cases $($required|Select-Object -First 4)"}
[void](New-Item -ItemType Directory -Force -Path $Out)
$cpu | Select-Object name,label,repetition_index,iterations,real_time,transitions,candidates,active_fraction,packed_lanes,workspace_bytes,items_per_second,evaluations,hits,bypasses,evictions,copied_lanes,peak_cached_bytes,cached_bytes,external_prefix_bytes,allocations,peak_bytes,copied_values |
    Export-Csv "$Out/google.csv" -UseQuotes AsNeeded
$catch | Export-Csv "$Out/catch.csv" -UseQuotes AsNeeded
$heap | Export-Csv "$Out/heap.csv" -UseQuotes AsNeeded
$gpu | Export-Csv "$Out/gpu.csv" -UseQuotes AsNeeded
$clients | Export-Csv "$Out/clients.csv" -UseQuotes AsNeeded
$device
"Validated Google $($cpu.Count), Catch2 $($catch.Count), heap $($heap.Count), GPU $($gpu.Count), frames $($clients.Count)"
