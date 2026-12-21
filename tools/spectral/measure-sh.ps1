#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Package)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/release-gpu").FullName
$exe="$root/build/almond/xmake/profile-release-gpu/artifacts/bin/almond-math-gpu-tests.exe"
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
foreach ($key in $manifest.results.Keys) {
    $variant,$kind,$name,$stage,$entry=$key.Split('/')
    if ($kind -eq 'modules') {continue}
    if ((Get-FileHash "$Package/$variant/$kind/$name.spv").Hash -ne $manifest.results[$key].hashes['client.spv']) {throw "$key invalid hash"}
}
& $exe (Resolve-Path $Package).Path --measure-sh > "$dir/sh.log"
if ($LASTEXITCODE) {throw 'SH GPU timing failed'}
$lines=Get-Content "$dir/sh.log"
if ($lines[-1] -ne "completed`tsh" -or @($lines -match "^device`t").Count -ne 1) {throw 'Missing hardware completion'}
$lines -match "^device`t"
$rows=$lines -match "^sh-time`t" | ConvertFrom-Csv -Delimiter "`t" -Header type,kind,operation,iteration,prepare,setup,upload,submit,wait,read,gpu,fold,elapsed,worst,index,covered,bytes
if ($rows.Count -ne 102) {throw 'Invalid row count'}
$summary=foreach($kind in 'source','ir'){
    foreach($op in 'eval','rotate','project'){
        $set=@($rows | Where-Object {$_.kind -eq $kind -and $_.operation -eq $op})
        $n=@{eval=4096;rotate=65536;project=1024}[$op]
        if ($set.Count -ne 17 -or ($set.iteration -join ',') -ne ((0..16) -join ',')) {throw "$kind/$op incomplete"}
        foreach ($r in $set){
            if ($r.covered -ne $n -or [int]$r.index -ge $n -or [double]$r.gpu -lt 0 -or ![double]::IsFinite([double]$r.worst)) {throw "$kind/$op invalid measurement"}
        }
        $warm=$set[2..16]
        $elapsed=$warm | ForEach-Object {[double]$_.elapsed} | Sort-Object
        $timestamps=$warm | ForEach-Object {[double]$_.gpu} | Sort-Object
        [pscustomobject]@{kind=$kind;op=$op;prepare=$set[0].prepare;setup=$set[0].setup;first=$set[0].elapsed;
            gpu_q1=$timestamps[3];gpu_us=$timestamps[7];gpu_q3=$timestamps[11];q1=$elapsed[3];total_us=$elapsed[7];q3=$elapsed[11];
            max_error=($set | ForEach-Object {[double]$_.worst}|Measure-Object -Maximum).Maximum;bytes=$set[0].bytes}
    }
}
$summary|Export-Csv "$dir/sh.csv"
$summary|Format-Table -AutoSize
