# Build consumers offline and check the actual host requirements, including transitive ones.
[CmdletBinding()]
param([string[]]$Profiles = @('debug','debug-numerical-strict','debug-multiprecision','debug-exact','debug-mpfr','debug-numerical-compare'))

$ErrorActionPreference = 'Stop'
$expected = @{
    'debug' = @()
    'release' = @()
    'debug-numerical-strict' = @()
    'debug-multiprecision' = @('boost/1.89.0')
    'debug-exact' = @('boost/1.89.0')
    'debug-mpfr' = @('gmp/6.3.0', 'mpfr/4.2.2')
    'debug-numerical-compare' = @('boost/1.89.0', 'gmp/6.3.0', 'mpfr/4.2.2')
    'release-numerical-compare' = @('benchmark/1.10.0', 'boost/1.89.0', 'catch2/3.16.1', 'gmp/6.3.0', 'mpfr/4.2.2')
}
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    foreach ($profile in $Profiles) {
        if (!$expected.ContainsKey($profile)) { throw "Unknown numerical profile $profile" }
        $target = 'almond-math-numerical-tests'
        $directory = "build/almond/xmake/profile-$profile"
        $report = almond build project --format json --offline --no-build-missing --profile $profile --target $target
        if ($LASTEXITCODE) { throw "$profile build failed. $report" }
        $graph = Get-Content -Raw -LiteralPath "$directory/conan-graph.json" | ConvertFrom-Json
        $actual = @($graph.graph.nodes.PSObject.Properties.Value |
            Where-Object { $_.context -eq 'host' -and $_.recipe -ne 'Consumer' } |
            ForEach-Object { ($_.ref -split '#')[0] } | Sort-Object)
        if (($actual -join ',') -ne ($expected[$profile] -join ',')) {
            throw "$profile has unexpected host dependencies [$actual]"
        }
        & "$directory/artifacts/bin/$target.exe"
        if ($LASTEXITCODE) { throw "$profile failed with exit code $LASTEXITCODE" }
        Write-Output "$profile passed [$actual]"
    }
}
finally { Pop-Location }
