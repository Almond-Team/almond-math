#Requires -Version 7.2
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir=[IO.Directory]::CreateDirectory("$root/build/spectral/sh-reference").FullName
if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vs=& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $vcvars=Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
    cmd.exe /d /c ('"'+$vcvars+'" >nul && set') | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1],$matches[2],'Process') } }
    if ($LASTEXITCODE) {throw 'Failed to prepare the MSVC compiler environment'}
}
$cuda="$root/REFERENCE/LichtFeld-Studio/src/training/rasterization/gsplat/SphericalHarmonicsCUDA.cu"
$dx="$root/REFERENCE/DirectXMath"
if ((Get-FileHash $cuda).Hash -ne '66A8753D29CDAC99ABA4F0B18E841D8EFDAE00D4BBBD8A9FE0DA0DA1ABC8FCB2') {
    throw 'Review the LichtFeld polynomial ranges before using a new source revision'
}
# Keep the reference expressions in the local build tree. Replace the CUDA load with a unit coefficient.
$lines=Get-Content $cuda
$lines[18..20] + $lines[378..413] | Set-Content "$dir/lighting.inl"
Push-Location $dir
try {
    & cl.exe /nologo /std:c++23 /O2 /EHsc "/I$root/include" "/I$root/tests" "/I$dx/Inc" "/I$dx/SHMath" "/I$dir" "$dx/SHMath/DirectXSH.cpp" "$root/tests/comparison/harmonics.cpp" /Fe:sh-reference.exe
    if ($LASTEXITCODE) {throw 'SH reference build failed'}
    & ./sh-reference.exe
    if ($LASTEXITCODE) {throw 'SH reference mismatch'}
} finally {
    Pop-Location
}
