#Requires -Version 7.2
[CmdletBinding()]
param(
    [ValidateSet('debug-gpu','release-gpu')][string]$Profile='debug-gpu',
    [string]$Package,
    [string]$Uuid,
    [switch]$Validation,
    [switch]$SdkLayersOnly,
    [switch]$Inject,
    [switch]$NoTimestamps,
    [switch]$Measure,
    [switch]$MeasureXYZ,
    [switch]$Offline
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
if (!$Package) { $Package=(& "$PSScriptRoot/build.ps1").Path }
$Package=(Resolve-Path $Package).Path
$reportDir="$root/build/gpu/reports"
[void][IO.Directory]::CreateDirectory($reportDir)
$base="$reportDir/$Profile-$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssffff'))"
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
$exe="$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-gpu-tests.exe"
$flags=@()
if ($MeasureXYZ) {
    if ($Profile -ne 'release-gpu' -or $Offline -or $Inject -or $Measure) {throw 'Use -MeasureXYZ alone with release-gpu hardware'}
    $flags+='--measure-xyz'
}
if ($Measure) {
    if ($Profile -ne 'release-gpu' -or $Offline -or $Inject) {throw 'Use -Measure with release-gpu hardware'}
    $flags+='--measure'
}
if ($Validation) { $flags+='--validation' }
if ($Inject) { $flags+='--inject' }
if ($NoTimestamps) { $flags+='--no-timestamps' }
if ($Offline) { $flags+='--offline' }
if ($Uuid) { $flags+="--uuid=$Uuid" }
$shaders=[ordered]@{}
$fp=[ordered]@{}
$dis=Join-Path $env:VULKAN_SDK 'Bin/spirv-dis.exe'
foreach($key in $manifest.results.Keys){
    $variant,$kind,$name,$stage,$entry=$key.Split('/')
    if ($kind -eq 'modules') {continue}
    $name="$variant/$kind/$name.spv"
    $hash=(Get-FileHash "$Package/$name").Hash
    if($hash -ne $manifest.results[$key].hashes['client.spv']) {throw "$key invalid hash"}
    $shaders[$name]=$hash
    if($name.EndsWith('/numeric.spv') -or $name.EndsWith('/foundations.spv')){
        $asm=& $dis "$Package/$name"
        if ($LASTEXITCODE) {throw "Disassembly failed for $name"}
        $fp[$name]=[ordered]@{
            modes=@($asm -match 'OpExecutionMode')
            noContraction=@($asm -match 'NoContraction').Count
            fmaInstructions=@($asm -match ' Fma ').Count
        }
        if ($variant -eq 'precise-column' -and !$fp[$name].noContraction) {throw "Missing NoContraction $name"}
    }
}
if ($SdkLayersOnly -and (!$Validation -or $Offline)) {throw 'Use -SdkLayersOnly with hardware validation'}
$explicitLayers=$env:VK_LAYER_PATH
$implicitLayers=$env:VK_IMPLICIT_LAYER_PATH
try {
    if ($SdkLayersOnly) {
        $sdkLayers=Join-Path $env:VULKAN_SDK 'Bin'
        if (!(Test-Path -LiteralPath "$sdkLayers/VkLayer_khronos_validation.json")) {throw 'SDK validation layer unavailable'}
        $env:VK_LAYER_PATH=$sdkLayers
        $env:VK_IMPLICIT_LAYER_PATH=[IO.Directory]::CreateDirectory("$base.no-implicit-layers").FullName
    }
    & $exe $Package @flags > "$base.tsv" 2> "$base.stderr"
    $rc=$LASTEXITCODE
} finally {
    if ($SdkLayersOnly) {
        $env:VK_LAYER_PATH=$explicitLayers
        $env:VK_IMPLICIT_LAYER_PATH=$implicitLayers
    }
}
$lines=@(Get-Content -LiteralPath "$base.tsv")
$device=$lines | Where-Object { $_.StartsWith("device`t") } | Select-Object -First 1
$errors=Get-Content -LiteralPath "$base.stderr" -Raw
$status=if ($rc) {'failed'} elseif ($Offline) {'offline'} elseif ($device -and $lines[-1] -eq "completed`thardware") {'hardware'} else {'incomplete'}
$sections=[ordered]@{
    numeric=@('numeric','shapes')
    foundations=@('foundations','volume')
    linalg=@('linalg','matrix')
    transforms=@('transforms')
    camera=@('camera','camera_diff','camera_full')
    color=@('color')
    packing=@('packing','half','compact')
    geometry=@('geometry')
    sampling=@('samples','samples32','blue','variation','area','philox','philox32','sobol','categorical','distributions','statistics','geometric_samples','geometric_samples32','mis_weights','markov','markov32','fields')
    ga=@('ga')
    fourier=@('fft_exchange','fft_local','fft_blocks','fft_transfer')
    harmonics=@('sh_basis','sh_rotation','sh_diff','sh_filter','mueller','psh')
    algebra=@('algebra')
}
if ($lines -contains "fft-lanes`t256") { $sections.fourier+=@('fft_short','fft_wide') }
$sent=@($lines -match '^dispatch\s' | ForEach-Object {$_.Split("`t")[1]})
$missingCopies=@(foreach($kind in 'source','ir'){
    foreach($group in 32,64){
        $copy=if ($group -eq 32) {'copy32'} else {'copy'}
        $path="precise-column/$kind/$copy.spv"
        foreach($count in 0,1,31,32,33,63,64,65,257){
            $op=if ($count) {'dispatch'} else {'empty'}
            $expected="$op`t$path`t$count`t$group"
            if (!$shaders[$path] -or $expected -notin $lines) { $expected }
        }
    }
})
$offlinePassed=$lines -contains "offline`tcomparisons-and-adapters`tpass"
if (($status -eq 'hardware' -and $missingCopies.Count) -or (!$rc -and !$offlinePassed)) { $status='incomplete' }
$coverage=[ordered]@{}
foreach($section in $sections.Keys) {
    $missing=@(foreach($kind in 'source','ir'){
        foreach($module in $sections[$section]) {
            $paths=@("precise-column/$kind/$module.spv")
            if ($module -eq 'numeric') {$paths+="fast-column/$kind/$module.spv"}
            if ($module -in 'matrix','algebra') {$paths+="precise-row/$kind/$module.spv"}
            foreach($path in $paths) { if($path -notin $sent -or !$shaders[$path]) { $path } }
        }
    })
    $coverage[$section]=@{missing=$missing; complete=(!$rc -and !$missing.Count -and $status -eq 'hardware')}
    if ($status -eq 'hardware' -and $missing.Count) { $status='incomplete' }
}
$foundations=$null
$foundationError=$null
if ($status -eq 'hardware') {
    try { $foundations=& "$PSScriptRoot/check-foundations.ps1" -Lines $lines }
    catch {
        $foundationError=$_.Exception.Message
        $status='incomplete'
        $coverage.foundations.complete=$false
    }
}
$algebra=$null
$algebraError=$null
$manifestHash=(Get-FileHash "$Package/manifest.json").Hash
$fractals=$null
$fractalError=$null
if ($status -eq 'hardware') {
    try {
        $fractals=& "$PSScriptRoot/check-fractals.ps1" -Lines $lines -Programs $shaders -Package $Package -ManifestHash $manifestHash
    } catch {
        $fractalError=$_.Exception.Message
        $status='incomplete'
    }
}
$coverage.fractals=@{complete=($null -ne $fractals)}
$splats=$null
$splatError=$null
if ($status -eq 'hardware') {
    try {
        $splats=& "$PSScriptRoot/check-splats.ps1" -Lines $lines -Programs $shaders -Package $Package -ManifestHash $manifestHash
    } catch {
        $splatError=$_.Exception.Message
        $status='incomplete'
    }
}
$coverage.splats=@{complete=($null -ne $splats)}
if ($status -eq 'hardware') {
    try {
        $algebra=& "$PSScriptRoot/check-algebra.ps1" -Lines $lines -Programs $shaders -Package $Package -ManifestHash $manifestHash -Device $device
    } catch {
        $algebraError=$_.Exception.Message
        $status='incomplete'
        $coverage.algebra.complete=$false
    }
}
$diff=$null
$diffError=$null
if ($status -eq 'hardware') {
    try {
        $diff=& "$PSScriptRoot/check-camera-diff.ps1" -Lines $lines -Programs $shaders -Package $Package
    } catch {
        $diffError=$_.Exception.Message
        $status='incomplete'
        $coverage.camera.complete=$false
    }
}
$measures=@($lines -match '^measure\s')
if ($Measure -and !$rc -and $device -and $measures.Count -eq 8 -and $lines[-1] -eq "completed`tmeasurements") {
    $status='measurements'
    foreach ($row in $measures) {
        $parts=$row.Split("`t")
        if ($parts[8] -ne 'no-separate-copy' -or ($NoTimestamps -and $parts[10] -ne 'unavailable')) { $status='incomplete' }
    }
}
$xyzError=$null
if ($MeasureXYZ -and !$rc -and $offlinePassed) {
    $program='precise-column/ir/measure_xyz.spv'
    try {
        & "$PSScriptRoot/check-xyz.ps1" -Lines $lines -ExpectedHash $shaders[$program] -ActualHash (Get-FileHash "$Package/$program").Hash -NoTimestamps:$NoTimestamps
        $status='xyz'
    } catch {
        $xyzError=$_.Exception.Message
        $status='incomplete'
    }
}
$report=[ordered]@{
    splats=$splats; splatError=$splatError
    fractals=$fractals; fractalError=$fractalError
    foundations=$foundations; foundationError=$foundationError
    algebra=$algebra; algebraError=$algebraError
    cameraDifferentiation=$diff; cameraDifferentiationError=$diffError
    xyz=@($lines -match '^xyz\s'); xyzError=$xyzError
    coverage=$coverage; timestampsDisabled=[bool]$NoTimestamps; measurements=$measures
    fp=$fp; observations=@($lines -match '^(fp32-|compact-|max-estimate-error)')
    stages=@{build='verified-hashes'; offline=$offlinePassed; deviceSelected=[bool]$device; missingCopies=$missingCopies
        requests=@($lines -match '^request\s').Count; empty=@($lines -match '^empty\s').Count; dispatches=$sent.Count}
    unavailable=@($lines -match 'unavailable' | Select-Object -Unique)
    sdkLayersOnly=[bool]$SdkLayersOnly
    loader=@($errors -split '\r?\n' -match '^loader ')
    validation=@($errors -split '\r?\n' -match '^validation ')
    excluded=@($lines -match '^excluded\s')
    result=$status; exitCode=$rc; profile=$Profile; package=$Package; flags=$flags
    manifest=(Get-FileHash "$Package/manifest.json").Hash; executable=(Get-FileHash $exe).Hash
    tools=$manifest.toolchain; programs=$shaders; device=$device
    log="$base.tsv"; diagnostics=$errors; failures=@($lines | Where-Object { $_.EndsWith("`tfail") })
    cases=@($lines | Where-Object { $_.StartsWith("case`t") }).Count
}
$report | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath "$base.json"
Write-Host "$status $($report.cases) cases $base.json"
if ($rc -or $status -eq 'incomplete') { throw "$status $foundationError $algebraError $diffError $xyzError $fractalError $splatError $errors $($report.failures)" }
