#Requires -Version 7.2
[CmdletBinding()]
param([ValidateSet('cl','clang-cl')][string]$Compiler='cl',
      [string]$Profile='release-batch',[switch]$Report,[switch]$WithBaseline,[switch]$SpectralControls)

$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$stage="$root/build/almond/xmake/profile-$Profile"
$graph=Get-Content -LiteralPath "$stage/conan-graph.json" -Raw | ConvertFrom-Json
$packages=$graph.graph.nodes.PSObject.Properties.Value
$benchmark=($packages | Where-Object ref -Like 'benchmark/*').package_folder
if (!(Test-Path "$benchmark/lib/benchmark.lib")) {throw "Prepare $Profile with Almond Build first"}
$vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$vcvars=Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
if(!$env:VCToolsInstallDir){
cmd.exe /d /c ('"'+$vcvars+'" >nul && set') | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1],$matches[2],'Process') }
}
}
$rev=git -C $root rev-parse HEAD
if ($LASTEXITCODE) {throw 'No revision'}
$out="$root/build/p01/$Profile/$Compiler"
if ($SpectralControls) { $out="$root/build/spectral/batch/$Compiler" }
[void][IO.Directory]::CreateDirectory($out)
$flags=@('/nologo','/MD','/O2','/DNDEBUG','/EHsc','/utf-8','/DBENCHMARK_STATIC_DEFINE','/DALMOND_BATCH_LAB',"/I$root/include","/I$benchmark/include")
if ($Compiler -eq 'cl'){
    $flags+='/std:c++23','/fp:precise'
    $version=(Get-Command cl.exe).Version.ToString()
    if($Report){$flags+='/Qvec-report:2'}
} else {
    $flags+='/clang:-std=c++23','/clang:-ffp-contract=off'
    $version=clang-cl --version
    if($Report){$flags+='/clang:-Rpass=loop-vectorize','/clang:-Rpass-missed=loop-vectorize','/clang:-Rpass-analysis=loop-vectorize'}
}
$parts=Get-Content -LiteralPath "$stage/xmake.lua" -Raw
$libraries=@()
$highway=($packages | Where-Object ref -Like 'highway/*').package_folder
$xsimd=($packages | Where-Object ref -Like 'xsimd/*').package_folder
if($highway){
    $flags+='/DALMOND_BATCH_HIGHWAY',"/I$highway/include"
    $libraries+="$highway/lib/hwy.lib"
}
if($xsimd){$flags+='/DALMOND_BATCH_XSIMD',"/I$xsimd/include"}
function Get-Sources([string]$Target) {
    $block=($parts.Split(('target("'+$Target+'")'),[StringSplitOptions]::None)[1] -split 'target_end\(\)')[0]
    foreach ($line in ($block -split '\n')) {
        if ($line -match 'add_files\(') {
            foreach ($m in [regex]::Matches($line,'"([^"]+\.cpp)"')) { $m.Groups[1].Value }
        }
    }
}
$batch=@(Get-Sources 'almond-math-batch')
$sources=@(Get-Sources 'almond-math-google-benchmarks')
if (!$batch.Count -or !($sources -match 'batch_stages.cpp')) {throw 'Regenerate the experimental Xmake profile'}
if ($SpectralControls) {
    $sources = @($sources | Where-Object { $_ -match '/(google_main|batch_reference|batch/(cpp|suite|sse2|distributions|layouts|stream_soa|stream_google))\.cpp$' })
    if ($sources.Count -ne 9) { throw 'Missing XYZ or Philox control sources in release-batch' }
    $flags += '/DALMOND_SPECTRAL_CONTROLS'
} elseif ($sources -match '/spectral/sampling_google.cpp$') {
    $sources += @(Get-Sources 'almond-math-stochastic')
}
if ($sources -match '/tangent_stages_google.cpp$') {
    $sources += @(Get-Sources 'almond-math-tangents')
    $sources += "$root/third_party/mikktspace/mikktspace.c"
    $flags += "/I$root/third_party/mikktspace"
}
if($WithBaseline) {
    $reference='92bfc6a036b7e737fcb446e6e69afc977b0e7ebd'
    # Isolate identical names, preserving the public wrapper and the original source.
    foreach($part in @{'baseline.cpp'='src/batch.cpp';'baseline.hpp'='include/almond/math/batch.hpp';
            'baseline_kernel.hpp'='include/almond/math/batch/detail/kernel.hpp'}.GetEnumerator()) {
        $raw=(git -C $root show "${reference}:$($part.Value)" | Out-String)
        if($LASTEXITCODE){throw "Missing $reference $($part.Value)"}
        $raw.Replace('almond::math::batch','almond::math::baseline').Replace(
            'almond/math/batch/detail/kernel.hpp','baseline_kernel.hpp') | Set-Content "$out/$($part.Key)"
    }
    $sources+="$out/baseline.cpp"
    $flags+='/DALMOND_BATCH_BASELINE',"/I$out"
}
$lib='almond-math-batch.lib'
$exe='almond-math-google-benchmarks.exe'
$timer=[Diagnostics.Stopwatch]::StartNew()
Push-Location $out
try {
    & $Compiler @flags /c @batch *> batch.log
    if ($LASTEXITCODE){throw "Batch build failed in $out/batch.log"}
    $objects=@($batch | ForEach-Object {[IO.Path]::GetFileNameWithoutExtension($_)+'.obj'})
    lib /nologo "/out:$lib" @objects
    if ($LASTEXITCODE){throw 'Cannot package batch'}
    $wide=@(Get-Sources 'almond-batch-lab-avx2')
    & $Compiler @flags /arch:AVX2 /c @wide *> wide.log
    if ($LASTEXITCODE){throw "AVX2 build failed in $out/wide.log"}
    $extra=@($wide | ForEach-Object {[IO.Path]::GetFileNameWithoutExtension($_)+'.obj'})
    if ($SpectralControls) {
        $scalar = @("$root/benchmarks/batch/scalar_xyz.cpp","$root/benchmarks/batch/stream_scalar.cpp")
        $disable = @()
        if ($Compiler -ne 'cl') { $disable = @('/clang:-fno-vectorize','/clang:-fno-slp-vectorize') }
        & $Compiler @flags @disable /c @scalar *> scalar.log
        if ($LASTEXITCODE) {throw "Scalar build failed in $out/scalar.log"}
        $extra += 'scalar_xyz.obj','stream_scalar.obj'
    }
    if ($SpectralControls) {
        & $Compiler @flags /c @sources *> benchmarks.log
        if ($LASTEXITCODE) {throw "Control compilation failed in $out/benchmarks.log"}
        $objects = @($sources | ForEach-Object {[IO.Path]::GetFileNameWithoutExtension($_)+'.obj'})
        & $Compiler @flags @objects @extra @libraries $lib "$benchmark/lib/benchmark.lib" shlwapi.lib "/Fe:$exe" *>> benchmarks.log
    } else {
        & $Compiler @flags @sources @extra @libraries $lib "$benchmark/lib/benchmark.lib" shlwapi.lib "/Fe:$exe" *> benchmarks.log
    }
    if ($LASTEXITCODE){throw "Benchmark build failed in $out/benchmarks.log"}
    if ($SpectralControls) {
        $sources += $scalar
        foreach ($unit in 'cpp','scalar_xyz','batch','batch_philox','stream_scalar','stream_soa') {
            llvm-objdump --disassemble --demangle "$unit.obj" > "$unit.asm"
            if ($LASTEXITCODE) { throw "Cannot disassemble $unit" }
        }
        [ordered]@{ scalarFlags=$disable; compiler=$Compiler; target='src/batch_dense.hpp' } |
            ConvertTo-Json | Set-Content control.json
    }
    $timer.Stop()
    [ordered]@{
        revision=$rev;compiler=$Compiler;version=$version;flags=$flags;librarySources=$batch;benchmarks=$sources
        baseline=$reference;wideSources=$wide; wideFlag='/arch:AVX2'
        headers=Get-ChildItem "$root/src/batch*.hpp","$root/benchmarks/batch/*.hpp","$root/tests/batch*.hpp","$root/include/almond/math/*.hpp" -Recurse -File | Get-FileHash | Select-Object Path,Hash
        hashes=(Get-FileHash ($batch+$sources+$wide+@($lib,$exe,"$benchmark/lib/benchmark.lib")) | Select-Object Path,Hash)
        packages=$packages.ref;seconds=$timer.Elapsed.TotalSeconds;exeBytes=(Get-Item $exe).Length
    } | ConvertTo-Json -Depth 5 | Set-Content build.json
    $out
} finally {Pop-Location}
