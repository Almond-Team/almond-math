#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
$r=Get-Content -LiteralPath $Report -Raw | ConvertFrom-Json -AsHashtable
if ($r.result -ne 'xyz') {throw 'Start with a successful XYZ run'}
$lines=Get-Content -LiteralPath $r.log
$shader='precise-column/ir/measure_xyz.spv'
$hash=$r.programs[$shader]
function Test-Series([string[]]$Data,[string]$Digest=$hash) {
    & "$PSScriptRoot/check-xyz.ps1" -Lines $Data -ExpectedHash $hash -ActualHash $Digest -NoTimestamps:$r.timestampsDisabled
}
function Assert-Rejected([string[]]$Data,[string]$Message,[string]$Digest=$hash) {
    try { Test-Series $Data $Digest } catch {
        if ($_.Exception.Message -like "XYZ $Message*") {return}
        throw
    }
    throw "Accepted $Message"
}
Test-Series $lines (Get-FileHash "$($r.package)/$shader").Hash
$index=[array]::IndexOf($lines,$r.xyz[0])
$broken=$lines.Clone()
$broken[$index+1]=$lines[$index]
Assert-Rejected $broken 'unexpected or duplicate'
Assert-Rejected @($lines | Where-Object {$_ -ne $lines[$index]}) 'missing'
Assert-Rejected $lines[0..($lines.Count-2)] 'incomplete'
Assert-Rejected $lines 'shader hash mismatch' ('0'*64)
$broken=$lines.Clone()
$broken[$index]=$broken[$index].Replace('pass','fail')
Assert-Rejected $broken 'value mismatch'
'XYZ report checks passed'
