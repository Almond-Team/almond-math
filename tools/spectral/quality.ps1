#Requires -Version 7.2
[CmdletBinding()]
param([string]$Base='2f841de01439878756704daccf006e1dedd31f3e',[ValidateRange(1,8)][int]$Jobs=2,[string]$BoostInclude,[switch]$Summarize)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
Push-Location $root
try {
$paths='release-benchmarks','debug-eigen','release-batch','debug'
$inc=foreach($profileName in $paths){
    $graph=Get-Content "build/almond/xmake/profile-$profileName/conan-graph.json" -Raw | ConvertFrom-Json
    foreach($d in $graph.graph.nodes.PSObject.Properties.Value.package_folder){if($d -and (Test-Path "$d/include")){"/I$d/include"}}
}
$flags=@('--driver-mode=cl','/EHsc','/std:c++latest','/MD','/Iinclude','/Ithird_party/mikktspace','/Ibuild/spectral/providers/pocketfft','/Ibuild/spectral/providers/VkFFT/vkFFT',"/I$env:VULKAN_SDK/Include",'/DALMOND_BATCH_LAB','/DBENCHMARK_STATIC_DEFINE','/DVKFFT_BACKEND=0') + @($inc|Sort-Object -Unique)
$dir=[IO.Directory]::CreateDirectory('build/spectral/tidy').FullName
$flags += @("/I$env:VULKAN_SDK/Include/glslang/Include","/Itests","/IREFERENCE/DirectXMath/Inc","/IREFERENCE/DirectXMath/SHMath","/Ibuild/spectral/sh-reference")
$flags+=@($inc |Where-Object {$_ -like "*eigen*"}|ForEach-Object {"$_/eigen3"})

$tree='include','src','benchmarks','tests','examples','tools/spectral'
if (!$BoostInclude -and (Test-Path 'build/almond/xmake/profile-debug-multiprecision/conan-graph.json')) {
    $graph=Get-Content 'build/almond/xmake/profile-debug-multiprecision/conan-graph.json' -Raw | ConvertFrom-Json
    $boost=($graph.graph.nodes.PSObject.Properties.Value|Where-Object ref -Like 'boost/*').package_folder
    if ($boost) { $BoostInclude="$boost/include" }
}
if ($BoostInclude) { $flags+="/I$BoostInclude" }
$files=@(git diff --name-only --diff-filter=ACMR $Base -- @tree)
if ($LASTEXITCODE) {throw 'Cannot determine modified files'}
$files+=@(git ls-files -o --exclude-standard -- @tree)
if ($LASTEXITCODE) {throw 'Cannot determine new files'}
$files=@($files -match '\.(cpp|hpp|h)$' | Sort-Object -Unique)
$units=@($files -match '\.cpp$')
if (!$units.Count) {throw 'Empty source list'}
clang-format --dry-run --Werror @files
if($LASTEXITCODE){throw 'Formatting failed'}
if (!$Summarize) {
    $failures=@($units | ForEach-Object -ThrottleLimit $Jobs -Parallel {
        $f=$_; $log=Join-Path $using:dir ($f.Replace('/','_')+'.log')
        $all=$using:flags
        clang-tidy $f -- @all *> $log
        if ($LASTEXITCODE) { "$f $LASTEXITCODE" }
    })
    if ($failures.Count) {throw "See $dir ($failures)"}
}
$logs=foreach($f in $units) {
    $p=Join-Path $dir ($f.Replace('/','_')+'.log')
    if (!(Test-Path $p) -or !(Get-Item $p).Length -or (Get-Item $p).LastWriteTimeUtc -lt (Get-Item $f).LastWriteTimeUtc){throw "Check $p"}
    $p
}
$errors=@(Select-String -LiteralPath $logs -Pattern ': (fatal )?error: ')
if($errors.Count){throw "$($errors[0])"}
$warnings=@(Select-String -LiteralPath $logs -Pattern ': warning: ' | ForEach-Object {$_.Line} | Sort-Object -Unique)
$categories=$warnings|ForEach-Object{if($_ -match '\[([\w-]+)\]$'){$Matches[1]}}|Group-Object|Sort-Object Count -Descending|Select-Object Name,Count
[ordered]@{format=(clang-format --version);files=$files.Count;units=$units.Count;errors=$errors.Count;uniqueDiagnostics=$warnings.Count;byCheck=@($categories)} |
    ConvertTo-Json -Depth 4 | Set-Content "$dir/summary.json"
Get-Content "$dir/summary.json" -First 7
} finally {Pop-Location}
