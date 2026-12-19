#Requires -Version 7.2
[CmdletBinding()]
param([string]$Profile='release-batch', [string]$Exe, [string]$BuildInfo,
      [string]$Filter='^(affine_points/soa|rsqrt/native)/65536$', [string]$Cases,
      [ValidateRange(1,1000)][int]$Repetitions=9,
      [ValidateRange(0,62)][int]$Processor=0,
      [ValidateRange(0.00001,60)][double]$Seconds=0.02)

$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$stage="$root/build/almond/xmake/profile-$Profile"
if (!$Exe) { $Exe="$stage/artifacts/bin/almond-math-google-benchmarks.exe" }
$Exe=(Resolve-Path -LiteralPath $Exe).Path
$out="$root/build/p01/runs/$Profile-$([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffff'))"
[void][IO.Directory]::CreateDirectory($out)
$mask=1L -shl $Processor
if (!($mask -band [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64())) { throw 'CPU unavailable' }
if ($Cases) {
    Copy-Item -LiteralPath $Cases -Destination "$out/cases.txt"
} else {
    & $Exe "--benchmark_filter=$Filter" --benchmark_list_tests=true > "$out/cases.txt"
    if ($LASTEXITCODE) {throw 'Cannot enumerate benchmarks'}
}
$time=$Seconds.ToString([Globalization.CultureInfo]::InvariantCulture)
$arguments=@("--benchmark_filter=$Filter","--benchmark_repetitions=$Repetitions",
    "--benchmark_min_time=$($time)s",'--benchmark_min_warmup_time=0.01',
    '--benchmark_enable_random_interleaving=true','--benchmark_out_format=json','--benchmark_out=raw.json')
$info=if ($BuildInfo) {Get-Content -LiteralPath $BuildInfo -Raw | ConvertFrom-Json}
else {Get-Content -LiteralPath "$stage/xmake.lua" -Raw}
$hash=(Get-FileHash -LiteralPath $Exe).Hash
$revision=git -C $root rev-parse HEAD
if ($LASTEXITCODE) {throw 'Missing source revision'}
[ordered]@{
    profile=$Profile; revision=$revision; executable=$Exe; sha256=$hash; argv=$arguments
    processor=$Processor; cpu=(Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0').ProcessorNameString
    os=[Environment]::OSVersion.VersionString; build=$info
} | ConvertTo-Json -Depth 7 | Set-Content "$out/environment.json"
# Pin the child before it initializes the benchmark clock. Restore the caller immediately.
$process=[Diagnostics.Process]::GetCurrentProcess()
$original=$process.ProcessorAffinity
$start=[Diagnostics.ProcessStartInfo]::new($Exe)
$start.WorkingDirectory=$out
$start.UseShellExecute=$false
$start.CreateNoWindow=$true
$start.RedirectStandardOutput=$true
$start.RedirectStandardError=$true
foreach ($arg in $arguments) { $start.ArgumentList.Add($arg) }
try {
    $process.ProcessorAffinity=[IntPtr]$mask
    $child=[Diagnostics.Process]::Start($start)
} finally { $process.ProcessorAffinity=$original }
$stdout=$child.StandardOutput.ReadToEndAsync()
$stderr=$child.StandardError.ReadToEndAsync()
$child.WaitForExit()
$stdout.Result | Set-Content "$out/stdout.log"
$stderr.Result | Set-Content "$out/stderr.log"
if ($child.ExitCode -or $hash -ne (Get-FileHash -LiteralPath $Exe).Hash) { throw "Invalid run in $out $($stderr.Result)" }
$summary = & "$PSScriptRoot/report.ps1" "$out/raw.json" "$out/cases.txt" $Repetitions
ConvertTo-Json -InputObject @($summary) | Set-Content "$out/summary.json"
$out
