#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Report)
$ErrorActionPreference='Stop'
$data=Get-Content -Raw -LiteralPath $Report | ConvertFrom-Json -AsHashtable
$lines=@(Get-Content -LiteralPath $data.log)
$check=Join-Path $PSScriptRoot check-fractals.ps1
function Test-FractalReportRejection([string]$Name,[string[]]$InputLines,[hashtable]$Programs) {
    try {
        $null=& $check -Lines $InputLines -Programs $Programs -Package $data.package -ManifestHash $data.manifest
    } catch { Write-Output "Rejected $Name"; return }
    throw "Accepted $Name"
}
$valid=& $check -Lines $lines -Programs $data.programs -Package $data.package -ManifestHash $data.manifest
if (!$valid.checks) {throw 'Empty baseline'}
$first=($lines -cmatch '^case\sfractal-')[0]
Test-FractalReportRejection 'missing' ($lines -cne $first) $data.programs
$duplicate=$lines.Clone()
$duplicate[[array]::IndexOf($duplicate,$first)+1]=$first
Test-FractalReportRejection 'duplicate' $duplicate $data.programs
$changed=@{}+$data.programs
$changed['precise-column/ir/variation.spv']='0'*64
Test-FractalReportRejection 'shader hash' $lines $changed
Test-FractalReportRejection 'compilation only' @('compiled','completed' + "`toffline") $data.programs
Test-FractalReportRejection 'no dispatch' ($lines -cnotmatch '^dispatch\s.*variation.spv\s') $data.programs
