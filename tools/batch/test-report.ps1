#Requires -Version 7.2
$ErrorActionPreference='Stop'
$temp=Join-Path $PSScriptRoot "../../build/p01/checks/$([guid]::NewGuid())"
$dirs=foreach ($id in 1,2) { [IO.Directory]::CreateDirectory("$temp/$id").FullName }
function New-Sample([string]$backend,[int]$n,[double]$time) {
    @{run_name="lab/xyz/f32/strict/soa/$backend/$n";run_type='iteration';label=$backend
      time_unit='ns';real_time=$time;bytes_per_element=24;repetition_index=0}
}
function Read-Trial($rows,$cases) {
    $cases | Set-Content "$temp/cases"
    @{benchmarks=$rows} | ConvertTo-Json | Set-Content "$temp/raw.json"
    & "$PSScriptRoot/report.ps1" "$temp/raw.json" "$temp/cases" 1
}
function Assert-Rejection([scriptblock]$Operation,[string]$Reason) {
    try { $null = & $Operation } catch { if ($_.Exception.Message -like "$Reason*") {return}; throw }
    throw "Accepted $Reason"
}
$a=New-Sample cpp 4 32
$b=New-Sample sse2 4 16
$c=New-Sample cpp 0 7
$list=@($a.run_name,$b.run_name,$c.run_name)
$rows=Read-Trial @($a,$b,$c) $list
if ($rows[0].median -ne 8 -or $rows[0].usefulGBps -ne 3 -or $rows[2].median -ne 7 -or $rows[2].unit -ne 'ns/call' -or $null -ne $rows[2].usefulGBps) {throw 'Wrong units'}
'Clock and rate checks passed'
Assert-Rejection { Read-Trial @($a,$b) $list } 'Unexpected result'
Assert-Rejection { Read-Trial @($a,$a,$b) $list } 'Duplicate'
$b.label='cpp'
Assert-Rejection { Read-Trial @($a,$b,$c) $list } 'Fallback'
foreach ($dir in $dirs) {
    @{cpu='test';processor=0;sha256='test';revision='test';profile='test'} | ConvertTo-Json | Set-Content "$dir/environment.json"
    $rows | ConvertTo-Json | Set-Content "$dir/summary.json"
}
function Get-TrialVerdict { (& "$PSScriptRoot/compare.ps1" -Runs $dirs).verdict }
if ((Get-TrialVerdict) -ne 'faster') {throw 'Win missing'}
$rows[1].q3=9
$rows | ConvertTo-Json | Set-Content "$($dirs[1])/summary.json"
if ((Get-TrialVerdict) -ne 'inconclusive') {throw 'Overlap missing'}
$rows[1].q1=$rows[1].median=9
foreach ($dir in $dirs) { $rows | ConvertTo-Json | Set-Content "$dir/summary.json" }
if ((Get-TrialVerdict) -ne 'slower') {throw 'Loss missing'}
$rows[1].name=$rows[1].name.Replace('strict','estimate')
$rows | ConvertTo-Json | Set-Content "$($dirs[1])/summary.json"
Assert-Rejection { Get-TrialVerdict } 'Missing comparable pair'
'Coverage and comparison checks passed'
