#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Package)
$ErrorActionPreference='Stop'
[System.Threading.Thread]::CurrentThread.CurrentCulture=[Globalization.CultureInfo]::InvariantCulture
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/release-gpu").FullName
$exe="$root/build/almond/xmake/profile-release-gpu/artifacts/bin/almond-math-gpu-tests.exe"
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
foreach ($key in $manifest.results.Keys) {
    $variant,$kind,$name,$stage,$entry=$key.Split('/')
    if ($kind -eq 'modules') {continue}
    if ((Get-FileHash "$Package/$variant/$kind/$name.spv").Hash -ne $manifest.results[$key].hashes['client.spv']) {throw "$key invalid hash"}
}
& $exe (Resolve-Path $Package).Path --measure-covariance > "$dir/covariance.log"
if ($LASTEXITCODE) {throw 'Covariance GPU timing failed'}
$lines=Get-Content "$dir/covariance.log"
if ($lines[-1] -ne "completed`tcovariance" -or @($lines -match "^device`t").Count -ne 1) {throw 'Missing hardware completion'}
$lines -match "^device`t"
$rows=$lines -match "^cov-time`t" | ConvertFrom-Csv -Delimiter "`t" -Header type,kind,operation,iteration,setup,gpu,elapsed,worst,count
if ($rows.Count -ne 136) {throw 'Invalid covariance row count'}
$summary=foreach($kind in 'source','ir'){
    foreach($op in 'diagonal','full','jvp','vjp'){
        $set=@($rows | Where-Object {$_.kind -eq $kind -and $_.operation -eq $op})
        if ($set.Count -ne 17 -or ($set.iteration -join ',') -ne ((0..16) -join ',')) {throw "$kind/$op incomplete"}
        foreach ($r in $set){
            if ($r.count -ne 65536 -or !([double]$r.gpu -gt 0) -or ![double]::IsFinite([double]$r.gpu) -or
                ![double]::IsFinite([double]$r.worst) -or [double]$r.worst -gt 2e-5) {throw "$kind/$op invalid measurement"}
        }
        $warm=$set[2..16]
        $elapsed=$warm | ForEach-Object {[double]$_.elapsed} | Sort-Object
        $timestamps=$warm | ForEach-Object {[double]$_.gpu} | Sort-Object
        [pscustomobject]@{kind=$kind;op=$op;setup=$set[0].setup;first=$set[0].elapsed;
            gpu_q1=$timestamps[3];gpu_us=$timestamps[7];gpu_q3=$timestamps[11];q1=$elapsed[3];total_us=$elapsed[7];q3=$elapsed[11];
            max_error=($set | ForEach-Object {[double]$_.worst}|Measure-Object -Maximum).Maximum;points=65536}
    }
}
$summary|Export-Csv "$dir/covariance.csv"
$summary|Format-Table -AutoSize
