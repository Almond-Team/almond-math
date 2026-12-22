#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Package,[switch]$ReadOnlyLogs,[switch]$Test,[string]$Baseline)
$ErrorActionPreference='Stop'
[System.Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
Set-StrictMode -Version Latest
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral").FullName
$exe="$root/build/almond/xmake/profile-release-gpu-compare/artifacts/bin/almond-math-gpu-tests.exe"
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
& "$PSScriptRoot/check-vkfft.ps1"
$receipt=[ordered]@{package=(Split-Path $Package -Leaf); exe=(Get-FileHash $exe).Hash
    build=$manifest.toolchain;profile='release-gpu-compare';VkFFT=(Get-Content "$PSScriptRoot/vkfft.json" -Raw|ConvertFrom-Json).revision
    shader=@{};cache='Fresh plans and pipeline handles, persistent driver cache uncontrolled'; seed=123456789; storage='FP32, mapped, dedicated, guarded';reference='FP64 pocketfft';checks='spirv-val vulkan1.2, reflected descriptors and push offsets, input and guards'}
foreach($variant in 'source','ir'){
    foreach($name in 'fft_blocks','fft_wide','fft_short','fft_transfer'){
        $key="precise-column/$variant/$name"
        $file="$Package/$key.spv"
        $digest=(Get-FileHash $file).Hash
        if ($manifest.results["$key/compute/main"].hashes['client.spv'] -ne $digest){throw "shader hash $key"}
        & "$env:VULKAN_SDK/Bin/spirv-val.exe" --target-env vulkan1.2 $file
        if($LASTEXITCODE){throw "Invalid $key"}
        $receipt.shader[$key]=$digest
    }
}
$logs='vkcontrol','extras','paired'
if ($ReadOnlyLogs) {
    $previous=Get-Content "$dir/fft-gpu.json" -Raw | ConvertFrom-Json -AsHashtable
    foreach ($field in 'exe','package','VkFFT') {
        if ($previous[$field] -ne $receipt[$field]) {throw "Mismatch in archived $field"}
    }
    foreach ($key in $receipt.shader.Keys) {
        if ($receipt.shader[$key] -ne $previous.shader[$key]) {throw "Changed shader $key"}
    }
    foreach ($key in $logs) {
        if ($previous.logs[$key] -ne (Get-FileHash "$dir/fft-$key.tsv").Hash) {throw "Stale FFT log $key"}
    }
}
function Assert-Spectrum($r){
    $n=[long]$r.x*$r.y*$r.z*$r.batch
    $expected=if($r.kind -eq 1){([math]::Floor($r.x/2)+1)*$r.y*$r.z*$r.batch}else{$n}
    foreach($metric in 'peak','l2','max','phase','energy'){
        if(![double]::IsFinite([double]$r.$metric) -or [double]$r.$metric -lt 0){throw "invalid $metric"}
    }
    if ($r.pass -ne 1 -or [long]$r.checked -ne $expected -or [long]$r.worst -ge $n -or [long]$r.worst -lt 0 -or
        [double]$r.max -ge 3e-5*[math]::Max(1.0,[double]$r.peak) -or [double]$r.l2 -ge 8e-6 -or
        [double]$r.energy -ge 2e-5 -or [double]$r.phase -ge .01 -or [long]$r.passes -lt 1){throw "invalid spectrum $($r.x) $($r.backend)"}
    $adapter='native'
    if($r.backend -eq 'vkfft' -and !$([int]$r.inplace)){
        if ($r.kind -eq 0 -and $n -eq 1){$adapter='identity'}
        if ($r.kind -eq 2 -and [int]$r.x -gt 4096 -and $r.y -eq 1 -and $r.z -eq 1){$adapter='padded-scratch'}
    }
    if($adapter -ne $r.adapter){throw 'undeclared adapter'}
}
function Assert-Pair($a,$v){
    if(!$v -or $v.backend -ne 'vkfft' -or $a.backend -ne 'almond'){throw 'missing VkFFT peer'}
    Assert-Spectrum $a
    Assert-Spectrum $v
    foreach($field in 'uuid','driver','queue','bits','period','x','y','z','batch','kind','direction','norm','signal','inplace','inputBytes','outputBytes'){
        if($a.$field -cne $v.$field){throw "mismatch $field"}
    }
}
function Add-Timing($row,$lines,$start){
    $prep=$lines[$start].Split("`t")
    if ($prep[0] -ne 'timing' -or [double]$prep[1] -le 0 -or [double]$prep[2] -lt [double]$prep[1]){throw 'cold setup'}
    $row.compile=$prep[1]
    $row.setup=$prep[2]
    $samples=$lines[($start+1)..($start+33)] | ConvertFrom-Csv -Delimiter "`t" -Header tag,i,h2d,submit,wait,d2h,total,gpu
    if(($samples.i -join ',') -ne ((0..32) -join ',') -or ($samples.tag -ne 'sample')){throw 'incomplete timing'}
    $row.first=$samples[0].total
    $row.firstGPU=$samples[0].gpu
    $resident=$samples[3..17]
    $full=$samples[18..32]
    if(@($resident | Where-Object {[double]$_.h2d -ne 0}).Count){throw 'resident upload'}
    if([int]$row.bits -lt 1 -or [int]$row.bits -gt 64 -or [double]$row.period -le 0 -or $samples.gpu -contains 'unavailable'){
        throw 'unavailable GPU timestamps'
    }
    foreach($metric in 'gpu','submit','wait','h2d','d2h','total'){
        $set=if($metric -in 'gpu','submit','wait'){$resident}else{$full}
        $v=$set|ForEach-Object {[double]$_.$metric}|Sort-Object
        if($v.Count -ne 15 -or $v[0] -lt 0 -or ![double]::IsFinite($v[14])){throw "invalid $metric"}
        $row["${metric}_q1"]=$v[3]
        $row[$metric]=$v[7]
        $row["${metric}_q3"]=$v[11]
    }
    $row.MpointsPerSecond=if($row.gpu -gt 0){[long]$row.x*$row.y*$row.z*$row.batch/$row.gpu}else{'below-resolution'}
}
function Read-Matrix($mode){
    $file="$dir/fft-$mode.tsv"
    if(!$ReadOnlyLogs){
        & $exe (Resolve-Path $Package).Path "--fft=$mode" > $file
        if($LASTEXITCODE){throw "Incomplete $mode, see $file"}
    }
    $lines=Get-Content $file
    if($lines[-1] -ne "completed`tfft" -or @($lines -match "^device`t").Count -ne 1 -or ($lines -match '^unavailable')){throw "Incomplete $mode"}
    $d=($lines -match "^device`t")[0].Split("`t")
    for ($i=0;$i -lt $lines.Count;$i++){
        if (!$lines[$i].StartsWith("spectrum`t")){continue}
        $r=[ordered]@{uuid=$d[1];device=$d[2];driver=$d[3];queue=$d[4];bits=$d[5];period=$d[6]}
        $fields='tag','backend','variant','x','y','z','batch','kind','direction','norm','signal','inplace','transpose','checked','max','worst','l2','phase','energy','passes','workspace','pass','peak','allocations','allocated','balanced','fused','inputBytes','outputBytes','adapter'
        $split=$lines[$i].Split("`t")
        if($fields.Count -ne $split.Count){throw 'schema'}
        for($k=0;$k -lt $fields.Count;$k++){$r[$fields[$k]]=$split[$k]}
        Assert-Spectrum $r
        if($mode -eq 'paired'){Add-Timing $r $lines ($i+1)}
        [pscustomobject]$r
    }
}
$control=@(Read-Matrix vkcontrol)
$extras=@(Read-Matrix extras)
if($control.Count -ne 24 -or $extras.Count -ne 120){throw 'incomplete controls'}
$all=@(Read-Matrix paired)
if($all.Count -ne 386 -or (@(($all+$extras+$control).uuid | Select-Object -Unique)).Count -ne 1){throw 'incomplete or different devices'}
function Get-Key($r){"$($r.x)x$($r.y)x$($r.z)/$($r.batch)/$($r.kind)/$($r.direction)"}
$peers=@{}
$seen=@{}
foreach($r in $all){
    $key=Get-Key $r
    $id="$key/$($r.variant)/$($r.transpose)/$($r.balanced)/$($r.fused)"
    if($seen.ContainsKey($id) -or $r.signal -ne 'noise' -or $r.norm -ne 0 -or $r.inplace -ne 0){throw "noncanonical $id"}
    $seen[$id]=$true
    if($r.backend -eq 'vkfft'){$peers[$key]=$r}
}
$shapes=@(1,7,16,63,64,65,257,1024,4096,65536,65537,1048576|ForEach-Object {"${_}x1x1/1"})
$shapes+='256x256x1/1','512x512x1/1','1024x1024x1/1','2048x2048x1/1','1920x1080x1/1','1536x1024x1/1','1009x769x1/1','32x32x32/1','64x64x64/1','128x128x128/1','4096x1x1/16','256x1x1/256','16x1x1/4096'
foreach($shape in $shapes){
    foreach($op in '0/0','0/1','1/0','2/1'){
        foreach($variant in 'source','ir','glslang'){
            if(!$seen["$shape/$op/$variant/0/1/1"]){throw "missing $shape/$op/$variant"}
            if($shape -notmatch 'x1x1/' -and $variant -ne 'glslang' -and !$seen["$shape/$op/$variant/1/1/1"]){throw "missing transpose $shape/$op/$variant"}
        }
    }
}
foreach($a in $all){
    if($a.backend -eq 'vkfft'){continue}
    $v=$peers[(Get-Key $a)]
    Assert-Pair $a $v
    $ratio=if($a.gpu -gt 0 -and $v.gpu -gt 0){$v.gpu/$a.gpu}else{'below-resolution'}
    $a | Add-Member -NotePropertyMembers ([ordered]@{fullRatio=$v.total/$a.total;vkAdapter=$v.adapter;deviceRatio=$ratio})
}
if($Test){
    $a=$all[1]
    $v=$peers[(Get-Key $a)]
    Assert-Pair $a $v
    foreach($field in 'uuid','backend','max','norm','adapter','checked','queue','bits'){
        $copy=$v.PSObject.Copy()
        $copy.$field=if($field -eq 'max'){'1000'}else{'99'}
        $rejected=$false
        try{Assert-Pair $a $copy}catch{$rejected=$true}
        if(!$rejected){throw "Accepted mutation of $field"}
    }
    $rejected=$false
    try{Assert-Pair $a $null}catch{$rejected=$true}
    if(!$rejected){throw 'Accepted missing comparator'}
    'Rejected nine invalid comparisons'
}
if ($Baseline) {
    # Compare one canonical resident IR run per input, never a best-of across variants.
    function Test-Canonical($row) {
        $row.backend -eq 'almond' -and $row.variant -eq 'ir' -and $row.transpose -eq 0 -and
            $row.balanced -eq 1 -and $row.fused -eq 1
    }
    $before = @{}
    foreach ($row in Import-Csv -LiteralPath $Baseline) {
        if (!(Test-Canonical $row)) {continue}
        $key = Get-Key $row
        if ($before.ContainsKey($key)) {throw "Duplicate baseline $key"}
        $before[$key] = $row
    }
    if ($before.Count -ne $peers.Count) {throw 'Incomplete baseline'}
    $comparison = foreach ($row in $all) {
        if (!(Test-Canonical $row)) {continue}
        $key = Get-Key $row
        if (!$before.ContainsKey($key)) {throw "Missing baseline $key"}
        $old = $before[$key]
        $vk = $peers[$key]
        Assert-Pair $old $vk
        foreach ($sample in $row,$old,$vk) {
            if (![double]::IsFinite([double]$sample.gpu) -or [double]$sample.gpu -le 0) {throw "No median for $key"}
        }
        [pscustomobject]@{
            x=$row.x; y=$row.y; z=$row.z; batch=$row.batch; kind=$row.kind; inverse=$row.direction
            baseline_us=[math]::Round([double]$old.gpu,3); almond_us=[math]::Round([double]$row.gpu,3)
            vkfft_us=[math]::Round([double]$vk.gpu,3)
            speedup=[math]::Round([double]$old.gpu/[double]$row.gpu,3)
            almond_over_vkfft=[math]::Round([double]$row.gpu/[double]$vk.gpu,3)
            old_compile_ms=[math]::Round([double]$old.compile/1000,3)
            compile_ms=[math]::Round([double]$row.compile/1000,3)
            vkfft_compile_ms=[math]::Round([double]$vk.compile/1000,3)
            workspace_bytes=$row.workspace; old_workspace_bytes=$old.workspace
        }
    }
    $comparison | Sort-Object {[long]$_.x}, {[long]$_.y}, batch, kind, inverse | Export-Csv "$dir/fft-comparison.csv"
}
$all | Sort-Object backend | Export-Csv "$dir/fft-gpu.csv"
($control+$extras) | Export-Csv "$dir/fft-controls.csv"
$receipt['uuid']=$all[0].uuid
$receipt['driver']=$all[0].driver
$receipt['samples']='1 first + 2 warm + 15 resident + 15 with exchange'
if (!$ReadOnlyLogs) {
    $receipt.logs=@{}
    foreach ($key in $logs) { $receipt.logs[$key]=(Get-FileHash "$dir/fft-$key.tsv").Hash }
    $receipt | ConvertTo-Json -Depth 8 | Set-Content "$dir/fft-gpu.json"
}
"Accepted $($control.Count) VkFFT controls, $($extras.Count) layout and signal checks, $($peers.Count) shared inputs, $($all.Count) timing series."
