param([string]$Destination = 'build/gs/measurements')
$ErrorActionPreference = 'Stop'
Push-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
try {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $flags = @('-std=c++23', '-O3', '-ffp-contract=off', '-Wall', '-Wextra', '-Werror', '-Wno-unused-local-typedef', '-Iinclude')
    $sources = @('benchmarks/gs/cost.hpp','benchmarks/gs/center_cost.cpp','benchmarks/gs/projection_cost.cpp',
        'include/almond/math/batch/gaussian_splatting.hpp','src/batch_splats.cpp','include/almond/math/batch/splat_pass.hpp',
        'include/almond/math/gs/appearance.hpp','include/almond/math/gs/parameters.hpp','include/almond/math/gs/projection.hpp',
        'include/almond/math/gs/conic.hpp','include/almond/math/numbers/compact.hpp')
    $manifest = foreach ($source in $sources) {
        [pscustomobject]@{file=$source; sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash}
    }
    $manifest | Export-Csv -Encoding ascii -Path (Join-Path $Destination 'batch_sources.csv')
    & clang++ --version
    $kernel = Join-Path $Destination 'center_kernel.obj'
    & clang++ @flags -Rpass=loop-vectorize -c src/batch_splats.cpp -o $kernel
    if ($LASTEXITCODE -ne 0) { throw 'center kernel failed to compile' }
    foreach ($case in @('center','projection')) {
        $exe = Join-Path $Destination "$($case)_cost.exe"
        $inputs = @("benchmarks/gs/$($case)_cost.cpp")
        if ($case -eq 'center') { $inputs += $kernel }
        & clang++ @flags @inputs -o $exe
        if ($LASTEXITCODE -ne 0) { throw "$case failed to compile" }
        $rows = & $exe
        if ($LASTEXITCODE -ne 0) { throw "$case skipped a size or failed equivalence checks" }
        $expected = if ($case -eq 'center') { 308 } else { 198 }
        if ($rows.Length -ne ($expected + 1)) { throw "$case returned an incomplete sample set" }
        $data = $rows | ConvertFrom-Csv
        $columns = if ($case -eq 'center') { @('rows','layout','request') } else { @('rows','cut_quarters','path') }
        $groups = $data | Group-Object -Property $columns
        if ($groups.Count * 11 -ne $expected) { throw "$case scenario count mismatch" }
        foreach ($group in $groups) {
            $values = $group.Group
            if ($values.Count -ne 11 -or ($values.repeat -join ',') -ne '0,1,2,3,4,5,6,7,8,9,10') {
                throw "$case missing or duplicated repeat"
            }
            $times = $values | ForEach-Object { [double]$_.total_ns / [int]$_.calls / [int]$_.rows } | Sort-Object
            Write-Output ('{0}: p10/50/90 {1:F4}/{2:F4}/{3:F4} ns/row, {4:F2} Mrow/s' -f $group.Name,$times[1],$times[5],$times[9],(1000/$times[5]))
        }
        if ($case -eq 'projection') {
            foreach ($set in ($data | Group-Object -Property rows,cut_quarters)) {
                if (($set.Group.checksum | Sort-Object -Unique).Count -ne 1) { throw "Projection checksum mismatch at $($set.Name)" }
            }
        }
        $rows | Set-Content -Encoding ascii -LiteralPath (Join-Path $Destination "$($case)_cycles.csv")
    }
}
finally {
    Pop-Location
}
