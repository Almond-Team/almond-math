#Requires -Version 7.2
[CmdletBinding()]
param(
    [string]$GpuReport,
    [ValidateSet('debug-numerical-compare','release-numerical-compare')]
    [string]$Profile='release-numerical-compare',
    [string]$Output='build/numerical/conformance.json'
)
$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    $exe="build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-numerical-tests.exe"
    $record=[ordered]@{
        profile=$Profile
        cpu='missing-profile'
        gpu='missing-report'
        workloads=[ordered]@{distortion=$false; camera=$false; orientation=$false; approximation=$false; volume=$false}
        complete=$false
    }
    if(Test-Path -LiteralPath $exe) {
        $record.binary=(Get-FileHash $exe).Hash
        $lines=@(& $exe)
        $record.cpu='failed'
        $record.diagnostics=$lines
        # The runner includes arc_cases, exact_roots, MPFR approximation and the corruption checks.
        if (!$LASTEXITCODE -and $lines -contains 'rejected bit sign multiplicity stride missing-root' -and
            @($lines -match '^distortion-pixels ').Count -eq 1) {
            $record.cpu='passed'
            foreach($key in 'distortion','camera','orientation','approximation') {$record.workloads[$key]=$true}
        }
    }
    if ($GpuReport -and (Test-Path -LiteralPath $GpuReport)) {
        $g=Get-Content -LiteralPath $GpuReport -Raw | ConvertFrom-Json
        $record.gpu='missing-device-or-incomplete'
        $record.device=$g.device
        $record.manifest=$g.manifest
        $record.gpuProfile=$g.profile
        if($g.device -and $g.result -eq 'hardware' -and $g.coverage.foundations.complete -and
           $g.foundations.checks -eq 17160 -and (Test-Path -LiteralPath $g.log)) {
            $rows=Get-Content -LiteralPath $g.log
            $checker="$PSScriptRoot/../gpu/check-foundations.ps1"
            $all=& $checker -Lines $rows
            $missing=@($rows -notmatch '^case\slocal-18\s')
            $accepted=$false
            try { $null=& $checker -Lines $missing; $accepted=$true } catch { $record.missingResult=$_.Exception.Message }
            if ($accepted) {throw 'Removed output was accepted'}
            $record.volume=$all.volume
            $record.gpu='hardware'
            $record.workloads.volume=$true
        }
    }
    $record.complete=$record.workloads.Values -notcontains $false
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent ([IO.Path]::GetFullPath($Output,(Get-Location).Path))))
    $record | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $Output
    if (!$record.complete) { throw "Incomplete run. See $Output" }
    Write-Output "Five numerical workloads passed. $Output"
} finally { Pop-Location }
