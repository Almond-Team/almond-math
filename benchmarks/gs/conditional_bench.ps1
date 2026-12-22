param([string]$Destination = 'build/gs/measurements')
$ErrorActionPreference = 'Stop'
Push-Location (Resolve-Path (Join-Path $PSScriptRoot '../..'))
try {
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $flags = @('-std=c++23', '-Iinclude', '-O3', '-DNDEBUG', '-Wall', '-Wextra', '-Werror', '-Wno-unused-local-typedef')
    $common = @('src/graph/cache.cpp', 'src/graph/plan.cpp', 'src/graph/storage.cpp', 'src/graph/execution.cpp', 'src/graph/node.cpp')
    $inputs = @('benchmarks/gs/cost.hpp','benchmarks/gs/conditional_cost.cpp','benchmarks/gs/graph_cost.cpp',
        'include/almond/math/gs/conditional.hpp','include/almond/math/gs/conditional_model.hpp',
        'include/almond/math/gs/conditional_spatial.hpp','include/almond/math/gs/graph.hpp',
        'include/almond/math/probability/gaussian.hpp','include/almond/math/probability/gaussian_conditioning.hpp') + $common
    $manifest = foreach ($source in $inputs) {
        [pscustomobject]@{file=$source; sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash}
    }
    $manifest | Export-Csv -Encoding ascii -Path (Join-Path $Destination 'conditional_sources.csv')
    & clang++ --version
    foreach ($case in @('conditional','graph')) {
        $exe = Join-Path $Destination "$($case)_cost.exe"
        $sources = @("benchmarks/gs/$($case)_cost.cpp")
        if ($case -eq 'graph') { $sources += $common }
        & clang++ @flags @sources -o $exe
        if ($LASTEXITCODE -ne 0) { throw "$case failed to compile" }
        $rows = & $exe
        if ($LASTEXITCODE -ne 0) { throw "$case failed equivalence checks" }
        $expected = if ($case -eq 'graph') { 1023 } else { 600 }
        if ($rows.Length -ne ($expected + 1)) { throw "$case returned an incomplete sample set" }
        $output = if ($case -eq 'graph') { 'conditional_graph.csv' } else { 'conditional_cycles.csv' }
        $rows | Set-Content -Encoding ascii -LiteralPath (Join-Path $Destination $output)
        Write-Output "$output ($expected observations)"
    }
}
finally {
    Pop-Location
}
