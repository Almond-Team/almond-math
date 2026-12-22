#Requires -Version 7.2
[CmdletBinding()]
param([string]$Eigen=$env:EIGEN_INCLUDE_DIR,[string]$Compiler='clang++')
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot/../.."
try {
    if (!$Eigen -or !(Test-Path -LiteralPath "$Eigen/Eigen/Core")) {throw 'Provide -Eigen with the Eigen include root'}
    foreach($header in 'Sophus/sophus/se3.hpp','libigl/include/igl/barycentric_coordinates.h','glm/glm/glm.hpp','LichtFeld-Studio/src/core/include') {
        if (!(Test-Path -LiteralPath "REFERENCE/$header")) {throw "Missing external dependency REFERENCE/$header"}
    }
    [void][IO.Directory]::CreateDirectory('build/gs')
    @'
bool gs_motion_tests();
bool gs_processing_tests();
int main() {
    if (!gs_motion_tests()) return 1;
    if (!gs_processing_tests()) return 2;
    return 0;
}
'@ | Set-Content build/gs/external.cpp
    & $Compiler -std=c++23 -O2 -Iinclude -isystem $Eigen -isystem REFERENCE/Sophus -isystem REFERENCE/libigl/include `
        -isystem REFERENCE/glm -isystem REFERENCE/LichtFeld-Studio/src/core/include -DSOPHUS_USE_BASIC_LOGGING `
        -DALMOND_GS_COMPARE_SOPHUS -DALMOND_GS_COMPARE_LIBIGL -DALMOND_GS_COMPARE_LICHTFELD `
        tests/gs/motion.cpp tests/gs/processing.cpp build/gs/external.cpp -o build/gs/external.exe
    if ($LASTEXITCODE) {throw 'External reference build failed'}
    & ./build/gs/external.exe
    if ($LASTEXITCODE) {throw "Reference tests failed ($LASTEXITCODE)"}
    'Passed Sophus, libigl and LichtFeld CPU comparisons'
} finally {Pop-Location}
