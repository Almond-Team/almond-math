#Requires -Version 7.2
param([Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
$r=Get-Content $Report -Raw | ConvertFrom-Json -AsHashtable
$lines=@(Get-Content $r.log | Where-Object {$_ -cmatch '^(device|completed|algebra-|request|dispatch|empty)'})
$check="$PSScriptRoot/check-algebra.ps1"
$valid=& $check $lines $r.programs $r.package $r.manifest $r.device
if ($valid.records -ne 17160 -or $valid.components -ne 211200) {throw 'Incomplete valid fixture'}
$valid
function Assert-AlgebraRejected([string[]]$Data,[string]$Pattern,[string]$Hash=$r.manifest,[string]$Device=$r.device) {
    try { $null=& $check $Data $r.programs $r.package $Hash $Device }
    catch {
        if ($_.Exception.Message -notmatch $Pattern) {throw}
        "Rejected $($_.Exception.Message)"
        return
    }
    throw "Accepted malformed report $Pattern"
}
$prefix="algebra-result`tprecise-column/source/algebra.spv`t1`t0`t"
function Find-AlgebraRow([string]$Label) {
    $i=[Array]::FindIndex([string[]]$lines,[Predicate[string]]{param($line) $line.StartsWith("$prefix$Label`t")})
    if ($i -lt 0) {throw "No $Label fixture"}
    return $i
}
$copy=$lines.Clone()
$copy[(Find-AlgebraRow 'right-update')]=$lines[(Find-AlgebraRow 'left-update')]
Assert-AlgebraRejected $copy 'Duplicate or unexpected.*left-update'
foreach ($name in 'layout','skin','right-vjp') {
    $copy=$lines.Clone()
    $i=Find-AlgebraRow $name
    $row=$copy[$i].Split("`t")
    if ($name -eq 'layout') {$row[6]='-1'} else {$row[5]='99'}
    $copy[$i]=$row -join "`t"
    Assert-AlgebraRejected $copy "Mismatch .*$name"
}
Assert-AlgebraRejected ($lines -notmatch 'precise-row/ir/algebra.spv') 'Missing dispatch'
Assert-AlgebraRejected $lines 'Stale algebra manifest' ('0'*64)
Assert-AlgebraRejected $lines 'device mismatch' $r.manifest 'stale-device'
