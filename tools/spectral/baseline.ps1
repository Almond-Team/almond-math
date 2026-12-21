#Requires -Version 7.2
[CmdletBinding()]
param([switch]$AlreadyBuilt)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$out = "$root/build/spectral/baseline"
[void][IO.Directory]::CreateDirectory($out)
$profiles = 'debug','release-batch','release-benchmarks','debug-gpu','release-gpu'
$revision = git -c "safe.directory=$($root.Replace('\','/'))" -C $root rev-parse HEAD
if ($LASTEXITCODE) { throw 'Cannot identify checkout' }
if (!$AlreadyBuilt) {
    foreach ($profile in $profiles) {
        almond build project --workspace $root --offline --profile $profile --non-interactive --format human *> "$out/$profile.log"
        if ($LASTEXITCODE) { throw "See $out/$profile.log" }
    }
}
$rows = [Collections.Generic.List[object]]::new()
function Invoke-CPUControl([string]$ProfileName, [string]$Target, [string[]]$Arguments = @()) {
    $bin = "$root/build/almond/xmake/profile-$ProfileName/artifacts/bin/almond-math-$Target.exe"
    $log = "$out/$ProfileName-$Target.log"
    & $bin @Arguments *> $log
    if ($LASTEXITCODE) { throw "See $log" }
    $rows.Add([ordered]@{
        profile = $ProfileName
        target = $Target
        sha256 = (Get-FileHash $bin).Hash
        arguments = $Arguments
        exitCode = 0
    })
}
foreach ($target in 'domain-tests','numerical-tests','ga-consumers','graphics-example') {
    Invoke-CPUControl debug $target
}
foreach ($name in 'release-batch','release-benchmarks') {
    $filter = if ($name -eq 'release-batch') { '^lab/xyz/f32/strict/soa/public/257/real_time$' } else { '^ad/camera/point/real_time$' }
    $json = "$out/$name.json"
    Invoke-CPUControl $name google-benchmarks @("--benchmark_filter=$filter",'--benchmark_min_time=0.01s',"--benchmark_out=$json",'--benchmark_out_format=json')
    $results = (Get-Content $json -Raw | ConvertFrom-Json).benchmarks
    if ($results.Count -ne 1 -or $results[0].name -cnotmatch $filter -or $results[0].error_occurred -or $results[0].skipped) {
        throw "$name did not execute its control benchmark"
    }
    $rows[-1].benchmark = $results[0].name
    Invoke-CPUControl $name catch2-benchmarks @('[benchmark]','--benchmark-samples','5','--benchmark-warmup-time','10')
    if (!(Select-String -LiteralPath "$out/$name-catch2-benchmarks.log" -Pattern 'add coefficients' -Quiet)) {
        throw "$name did not execute its Catch2 control"
    }
}
$package = & "$root/tools/gpu/build.ps1"
foreach ($mode in 'debug-gpu','release-gpu','xyz') {
    $xyz = $mode -eq 'xyz'
    $name = if ($xyz) { 'release-gpu' } else { $mode }
    $log = & "$root/tools/gpu/test.ps1" -Profile $name -Package $package.Path -MeasureXYZ:$xyz 6>&1
    $log | Out-Host
    $end = [string]@($log)[-1]
    if ($end -notmatch '^(hardware|xyz) [0-9]+ cases (.+\.json)$') { throw "Missing $mode report" }
    $report = Get-Content -LiteralPath $Matches[2] -Raw | ConvertFrom-Json
    $expected = if ($xyz) { 'xyz' } else { 'hardware' }
    if ($report.result -ne $expected -or !$report.device -or $report.failures.Count -or
        ($xyz -and $report.xyz.Count -ne 56) -or (!$xyz -and (!$report.coverage.sampling.complete -or !$report.coverage.camera.complete))) {
        throw "Unverified $mode control"
    }
    $rows.Add([ordered]@{
        profile = $name
        target = $mode
        sha256 = $report.executable
        manifest = $report.manifest
        device = $report.device
        checks = $report.cases
        xyz = $report.xyz.Count
        unavailable = $report.unavailable
        excluded = $report.excluded
        exitCode = $report.exitCode
    })
}
[ordered]@{ revision = $revision; rows = $rows } | ConvertTo-Json -Depth 8 | Set-Content "$out/controls.json"
Write-Output "$out/controls.json"
