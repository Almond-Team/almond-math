#Requires -Version 7.2
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    if (!$env:VCToolsInstallDir) {
        $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $vcvars = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
        cmd.exe /d /c ('"' + $vcvars + '" >nul && set') | ForEach-Object {
            if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
        }
    }

    foreach ($compiler in 'cl','clang-cl') {
        foreach ($mode in 'precise','strict') {
            $out = "build/numerical/$compiler-$mode"
            [void][IO.Directory]::CreateDirectory($out)
            $flags = @('/nologo','/MD','/O2','/EHsc','/utf-8','/Iinclude',"/fp:$mode")
            if ($compiler -eq 'cl') { $flags += '/std:c++23' }
            else { $flags += '/clang:-std=c++23' }
            $exe = "$out/contract.exe"
            & $compiler @flags "/Fo$out/" "/Fe$exe" tests/precision_contracts.cpp tests/precision_peer.cpp tests/numerical_profiles.cpp tests/numerical_cost.cpp tests/compact_numbers.cpp tests/fixed_accumulation.cpp tests/intervals.cpp tests/multicomplex.cpp tests/polynomial.cpp tests/roots.cpp tests/interpolation.cpp tests/quadrature.cpp tests/ode.cpp
            if ($LASTEXITCODE) { throw "$compiler $mode compilation failed" }
            & $exe
            if ($LASTEXITCODE) { throw "$compiler $mode failed" }
            Write-Output "$compiler $mode passed $flags"
        }
        $out = "build/numerical/$compiler-fast"
        [void][IO.Directory]::CreateDirectory($out)
        $fast = $flags -replace '/fp:strict','/fp:fast'
        & $compiler @fast "/Fo$out/" "/Fe$out/reject.exe" tests/interval_fast.cpp
        if ($LASTEXITCODE) { throw "$compiler fast probe compilation failed" }
        & "$out/reject.exe"
        if ($LASTEXITCODE) { throw "$compiler fast reported a verified interval" }
        Write-Output "$compiler fast rejected"
    }
}
finally { Pop-Location }
