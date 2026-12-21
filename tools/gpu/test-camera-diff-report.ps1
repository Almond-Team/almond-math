#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
$r=Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json -AsHashtable
$lines=Get-Content -LiteralPath $r.log
$check="$PSScriptRoot/check-camera-diff.ps1"
$valid=& $check -Lines $lines -Programs $r.programs -Package $r.package
if ($valid.records -ne 12452) {throw 'Unexpected valid result set'}
function Assert-CameraRejected([string[]]$Data,$Programs,[string]$Pattern) {
    try {
        $null=& $check -Lines $Data -Programs $Programs -Package $r.package
    } catch {
        if ($_.Exception.Message -notmatch $Pattern) {throw}
        Write-Output "Rejected $($_.Exception.Message)"
        return
    }
    throw "Accepted malformed differential report ($Pattern)"
}
$prefix="diff-result`tprecise-column/source/camera_diff.spv`t1`t0`t"
$index=[Array]::FindIndex([string[]]$lines,[Predicate[string]]{param($line) $line.StartsWith($prefix+'VJP')})
if ($index -lt 0) {throw 'Missing VJP fixture'}
Assert-CameraRejected ($lines -cne $lines[$index]) $r.programs 'Missing camera differential'
$copy=$lines.Clone()
$copy[$index]=($lines | Where-Object { $_.StartsWith($prefix+'JVP') } | Select-Object -First 1)
Assert-CameraRejected $copy $r.programs 'Duplicate or unexpected'
$bad=$r.programs.Clone()
$bad['precise-column/source/camera_diff.spv']='0'*64
Assert-CameraRejected $lines $bad 'Artifact mismatch'
$copy=$lines.Clone()
$index=[Array]::FindIndex([string[]]$copy,[Predicate[string]]{param($line) $line.StartsWith($prefix+'D2')})
$copy[$index]=$copy[$index] -replace '[^\t]+$','99'
Assert-CameraRejected $copy $r.programs 'Mismatch .*D2'
Assert-CameraRejected ($lines -notmatch '^device\s') $r.programs 'device identity'
Assert-CameraRejected ($lines -notmatch '/ir/camera_diff.spv') $r.programs 'Missing empty'
Assert-CameraRejected ($lines -notmatch '/ir/camera_full.spv') $r.programs 'Missing empty'
Assert-CameraRejected ($lines -notmatch '^diff-result\s.*camera_full.spv\s22\s0\sVJP\s11\s') $r.programs 'Missing camera differential'
