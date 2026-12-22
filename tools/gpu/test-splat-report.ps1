#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
$data=Get-Content -Raw -LiteralPath $Report | ConvertFrom-Json -AsHashtable
$lines=@(Get-Content -LiteralPath $data.log | Where-Object {$_ -cmatch '^(case\ssplat-|splat-chain\s|device\s|completed\s|(dispatch|request)\s.*/splat_)'})
$check=Join-Path $PSScriptRoot check-splats.ps1
function Test-SplatReportRejection([string]$Name,[string[]]$InputLines,[hashtable]$Programs) {
    try {
        $null=& $check -Lines $InputLines -Programs $Programs -Package $data.package -ManifestHash $data.manifest
    } catch { Write-Output "Rejected $Name"; return }
    throw "Accepted $Name"
}
$valid=& $check -Lines $lines -Programs $data.programs -Package $data.package -ManifestHash $data.manifest
if (!$valid.checks) {throw 'Missing hardware baseline'}
$first=($lines -cmatch '^case\ssplat-')[0]
Test-SplatReportRejection 'missing case' ($lines -cne $first) $data.programs
$duplicate=$lines.Clone()
$duplicate[[array]::IndexOf($duplicate,$first)+1]=$first
Test-SplatReportRejection 'duplicate' $duplicate $data.programs
$changed=@{}+$data.programs
$changed['precise-column/ir/splat_sample.spv']='0'*64
Test-SplatReportRejection 'shader hash' $lines $changed
Test-SplatReportRejection 'missing view' ($lines -cnotmatch '^splat-chain\sir\s137\s') $data.programs
Test-SplatReportRejection 'source only' ($lines -cnotmatch '\sir/') $data.programs
Test-SplatReportRejection 'offline' @('compiled','completed' + "`toffline") $data.programs
Test-SplatReportRejection 'no dispatch' ($lines -cnotmatch '^dispatch\s.*splat_layout.spv\s') $data.programs
