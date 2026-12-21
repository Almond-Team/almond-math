#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile='release-batch',[switch]$BuildOnly,[ValidateRange(0,62)][int]$Processor=0)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$graph=Get-Content "$root/build/almond/xmake/profile-$Profile/conan-graph.json" -Raw | ConvertFrom-Json
$bench=($graph.graph.nodes.PSObject.Properties.Value|Where-Object ref -Like 'benchmark/*').package_folder
if(!(Test-Path "$bench/lib/benchmark.lib")){throw "Prepare $Profile first"}
$vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars=Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
cmd.exe /d /c ('"'+$vcvars+'" >nul && set') | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1],$matches[2],'Process') } }

$protocol=(Get-Content "$PSScriptRoot/controls.json" -Raw|ConvertFrom-Json).timing
$src=@('benchmarks/google_main.cpp','benchmarks/batch/field_google.cpp','benchmarks/batch/field_kernels.cpp')|ForEach-Object {"$root/$_"}
$scalar="$root/benchmarks/batch/field_kernels.cpp"
$previous=[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity
try {
    [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr](1L -shl $Processor)
    $results=foreach($cc in 'cl','clang-cl'){
        $dir=[IO.Directory]::CreateDirectory("$root/build/spectral/field-batch/$cc").FullName
        Push-Location $dir
        try{
            $flags=@('/nologo','/MD','/O2','/DNDEBUG','/EHsc','/utf-8','/DBENCHMARK_STATIC_DEFINE','/DALMOND_SPECTRAL_CONTROLS',"/I$root/include","/I$bench/include")
            $disable=@()
            if($cc -eq 'cl'){
                $flags+='/std:c++23','/fp:precise','/Qvec-report:2'
                $disable+='/O1','/fp:strict'
                $version=(Get-Command cl.exe).Version.ToString()
            }else{
                $flags+='/clang:-std=c++23','/clang:-ffp-contract=off','/clang:-Rpass=loop-vectorize','/clang:-Rpass-missed=loop-vectorize'
                $disable+='/clang:-fno-vectorize','/clang:-fno-slp-vectorize'
                $version=clang-cl --version
            }
            & $cc @flags @disable /DALMOND_FIELD_SCALAR /c $scalar /Fofield_scalar.obj *> scalar.log
            if($LASTEXITCODE){throw "Check $dir/scalar.log"}
            & $cc @flags /c @src *> build.log
            if($LASTEXITCODE){throw "Check $dir/build.log"}
            $obj=$src|ForEach-Object {[IO.Path]::GetFileNameWithoutExtension($_)+'.obj'}
            $exe='almond-math-google-benchmarks.exe'
            & $cc /nologo @obj field_scalar.obj "$bench/lib/benchmark.lib" shlwapi.lib "/Fe:$exe" *>> build.log
            if($LASTEXITCODE){throw "Check link in $dir/build.log"}
            $units=foreach($name in 'scalar','kernels'){
                llvm-objdump --disassemble --demangle "field_$name.obj" > "$name.asm"
                if($LASTEXITCODE){throw "Missing objdump $name"}
                $asm=Get-Content "$name.asm" -Raw
                $packed=$asm -match '\bv?mulpd\b' -and $asm -match '\bv?addpd\b'
                if($name -eq 'scalar' -and ($asm -match '\bv?(mul|add|sub|cmp\w*)pd\b' -or $asm -notmatch '\bv?mulsd\b')){throw "Invalid scalar control $cc"}
                [pscustomobject]@{kernel=$name;packed=$packed;hash=(Get-FileHash "$name.asm").Hash}
            }
            [ordered]@{compiler=$cc;version=$version;flags=$flags;disable=$disable;processor=$Processor;units=$units;
                assets=Get-FileHash ($src+@("$root/benchmarks/batch/field_kernels.hpp",$exe,"$bench/lib/benchmark.lib"))|Select-Object Path,Hash}|ConvertTo-Json -Depth 5|Set-Content build.json
            if($BuildOnly){continue}
            foreach($series in 1..$protocol.series){
                & "./$exe" '--benchmark_filter=^field/' --benchmark_enable_random_interleaving=true --benchmark_min_time=0.001s "--benchmark_repetitions=$($protocol.repetitions)" --benchmark_out_format=json "--benchmark_out=$series.json" *> "$series.log"
                if($LASTEXITCODE){throw "Benchmark failed $cc"}
                $rows=@((Get-Content "$series.json" -Raw|ConvertFrom-Json).benchmarks | Where-Object run_type -eq iteration)
                $groups=@($rows|Group-Object name)
                if($groups.Count -ne 260){throw "Missing cases $cc"}
                foreach($group in $groups){
                    if($group.Count -ne $protocol.repetitions -or @($group.Group.repetition_index|Sort-Object -Unique).Count -ne $protocol.repetitions){throw 'Missing samples'}
                    foreach($row in $group.Group){if($row.error_occurred -or $row.skipped -or $row.time_unit -ne 'ns' -or !($row.real_time -gt 0)){throw "Invalid $($row.name)"}}
                    $values=$group.Group.real_time|Sort-Object
                    $parts=$group.Name.Split('/')
                    [pscustomobject]@{compiler=$cc;series=$series;operation=$parts[1];path=$parts[2];batch=$parts[3];stride=$parts[4];reuse=$parts[5];q1_ns=[math]::Round($values[3]);median_ns=[math]::Round($values[7]);q3_ns=[math]::Round($values[11])}
                }
            }
        }finally{Pop-Location}
    }
    if(!$BuildOnly){$results|Export-Csv "$root/build/spectral/field-batch.csv"}
}finally{[Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=$previous}
