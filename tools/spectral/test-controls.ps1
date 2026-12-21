#Requires -Version 7.2
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$dir = [IO.Directory]::CreateDirectory("$root/build/spectral/checks").FullName
# Synthetic reports exercise the verifier only. These rows are never used as measurements.
$fixture = @{
    schema = 1
    protocol = 'spectral-controls-v1'
    seed = 123456789
    independentReplicates = 16
    samplesPerReplicate = 4096
    rows = @(
        @{ id='v1-first'; rule='exact'; value=1051926730 }
        @{ id='real-spectrum-7'; rule='exact'; value=4 }
        @{ id='impulse-4-imag1'; rule='fp64'; value=-1.0 }
        @{ id='area-solid-angle'; rule='fp32'; value=0.5000001 }
        @{ id='sh0'; rule='fp64'; value=0.28209479177387814 }
        @{ id='cdf-first'; rule='bernoulli'; counts=@(1024)*16 }
        @{ id='cdf-last'; rule='bernoulli'; counts=@(3072)*16 }
    )
} | ConvertTo-Json -Depth 6
$fixture | Set-Content "$dir/fixture.json"
& "$PSScriptRoot/check-controls.ps1" -Report "$dir/fixture.json"
$invalid = [ordered]@{
    seed = { $sample.seed++ }
    missing = { $sample.rows = $sample.rows[1..6] }
    duplicate = { $sample.rows += $sample.rows[0] }
    precision = { $sample.rows[2].rule = 'fp32' }
    nan = { $sample.rows[3].value = [double]::NaN }
    infinity = { $sample.rows[4].value = [double]::PositiveInfinity }
    error = { $sample.rows[4].value += 0.0001 }
    bias = { $sample.rows[5].counts = @(1400)*16 }
    incomplete = { $sample.rows[6].counts = @(3072)*15 }
}
foreach ($case in $invalid.Keys) {
    $sample = $fixture | ConvertFrom-Json -AsHashtable
    & $invalid[$case]
    $sample | ConvertTo-Json -Depth 6 | Set-Content "$dir/$case.json"
    try {
        $null = & "$PSScriptRoot/check-controls.ps1" -Report "$dir/$case.json"
    } catch {
        Write-Output "Rejected $case"
        continue
    }
    throw "Accepted malformed report $case"
}
