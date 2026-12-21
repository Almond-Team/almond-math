#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('wavelets','sphere','markov','points','modes','fields','clifford')][string]$Suite,[switch]$ReadOnly)
$ErrorActionPreference='Stop'
[System.Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$bin="$root/build/almond/xmake/profile-release-benchmarks/artifacts/bin/almond-math-google-benchmarks.exe"
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/release-benchmarks/$Suite").FullName
$timing=(Get-Content "$PSScriptRoot/controls.json" -Raw | ConvertFrom-Json).timing
$expected=@{wavelets=18;clifford=16;fields=24;modes=10;points=12;markov=12;sphere=6}
$summary=foreach($series in 1..$timing.series){
    if(!$ReadOnly){
        & $bin "--benchmark_filter=^$Suite/" --benchmark_min_time=0.002s --benchmark_enable_random_interleaving=true "--benchmark_repetitions=$($timing.repetitions)" --benchmark_out_format=json "--benchmark_out=$dir/$series.json" *> "$dir/$series.log"
        if($LASTEXITCODE){throw "Check $dir/$series.log"}
    }
    $json=Get-Content "$dir/$series.json" -Raw|ConvertFrom-Json
    $groups=@($json.benchmarks | Where-Object run_type -eq iteration | Group-Object name)
    if($groups.Count -ne $expected[$Suite]){throw "Unexpected $($groups.Count) groups"}
    foreach($group in $groups){
        $rows=$group.Group
        if($rows.Count -ne $timing.repetitions -or $rows.error_occurred -contains $true -or $rows[0].time_unit -ne 'ns'){throw "Failed $($group.Name)"}
        $v=$rows.real_time | Sort-Object
        $result=[ordered]@{series=$series;name=$group.Name;repetitions=$rows.Count;q1_ns=$v[3];median_ns=$v[7];q3_ns=$v[11]}
        foreach($key in $rows[0].PSObject.Properties.Name){
            if($key -notin 'name','family_index','per_family_instance_index','run_name','run_type','repetitions','repetition_index','threads','iterations','real_time','cpu_time','time_unit'){
                $result[$key]=$rows[0].$key
            }
        }
        if($result.ess){$result['effective_per_second']=$result.ess*1e9/$v[7]}
        if($result.samples){$result['Msamples_per_s']=$result.samples*1000/$v[7]}
        [pscustomobject]$result
    }
}
$summary | Export-Csv "$dir/summary.csv"
"Verified $($summary.Count) groups with $($timing.repetitions) repetitions in $dir"
