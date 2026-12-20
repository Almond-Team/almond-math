# Compile the local reference checks in an MSVC developer shell after debug-eigen.
param([string]$References = 'REFERENCE')
$ErrorActionPreference = 'Stop'
$out = 'build/foundations/providers'
New-Item -ItemType Directory -Force $out | Out-Null
$manifest = Get-Content 'build/almond/xmake/profile-debug-eigen/conan-graph.json' -Raw
$eigen = ([regex]::Match($manifest, '"([^"]+?include[\\\\/]+eigen3)"').Value | ConvertFrom-Json)
if (!$eigen -or !(Test-Path "$eigen/Eigen/Core")) { throw 'Run debug-eigen first' }
function Read-PinnedSource([string]$Name,[string]$Revision,[string]$File) {
    $repo = (Resolve-Path "$References/$Name").Path.Replace('\','/')
    $content = git -c "safe.directory=$repo" -C $repo show "${Revision}:$File"
    if ($LASTEXITCODE) {throw "Unavailable $Name $Revision"}
    return ($content -join "`n")
}
# Use the actual WXYZ Plus Jacobian and its order definition without linking the Ceres solver.
$revision = 'b9ed99694a5604fe36ce501950ddf113f81913a8'
$manifold = Read-PinnedSource 'ceres-solver' $revision 'internal/ceres/manifold.cc'
$rotation = Read-PinnedSource 'ceres-solver' $revision 'include/ceres/rotation.h'
$order = [regex]::Match($rotation,'(?ms)^struct CeresQuaternionOrder \{.*?^\};').Value
$jacobian = [regex]::Match($manifold,'(?ms)^template <typename Order>\ninline void QuaternionPlusJacobianImpl\(.*?^\}').Value
if (!$order -or !$jacobian) {throw 'Missing Ceres reference'}
"#pragma once`nnamespace ceres {`n$order`n$jacobian`n}" | Set-Content "$out/ceres_jacobian.hpp" -Encoding ascii
foreach ($source in @(
    @('Sophus','d0b7315a0d90fc6143defa54596a3a95d9fa10ec','sophus'),
    @('smooth','08c5d55bd6756526ea9d83fea4685e4ed6fc6186','include/smooth')
)) {
    $name,$rev,$tree=$source
    $repo=(Resolve-Path "$References/$name").Path.Replace('\','/')
    $archive=Join-Path (Resolve-Path $out) "$name-$rev.zip"
    git -c "safe.directory=$repo" -C $repo archive --format=zip "--output=$archive" $rev -- $tree
    if ($LASTEXITCODE) { throw "Unavailable $name $rev" }
    Expand-Archive -LiteralPath $archive -DestinationPath "$out/$name" -Force
}
$version = Read-PinnedSource 'smooth' '08c5d55bd6756526ea9d83fea4685e4ed6fc6186' 'config/version.hpp.in'
$version.Replace('@CMAKE_PROJECT_VERSION_MAJOR@','1').Replace('@CMAKE_PROJECT_VERSION_MINOR@','1').Replace('@CMAKE_PROJECT_VERSION_PATCH@','0').Replace('@CMAKE_PROJECT_VERSION@','1.1.0') | Set-Content "$out/smooth/include/smooth/version.hpp" -Encoding ascii
cl.exe /nologo /std:c++23 /bigobj /EHsc /utf-8 /Iinclude "/I$eigen" "/I$out" "/I$out/Sophus" "/I$out/smooth/include" "/Fo$out/lie.obj" "/Fe$out/lie.exe" tools/algebra/lie_references.cpp
if ($LASTEXITCODE) {throw 'Reference build failed'}
& "$out/lie.exe"
if ($LASTEXITCODE) {throw 'Reference mismatch'}

$igl = "$out/libigl/igl"
New-Item -ItemType Directory -Force $igl | Out-Null
foreach ($file in 'igl_inline.h','dqs.h','dqs.cpp','parallel_for.h','default_num_threads.h','default_num_threads.cpp') {
    Read-PinnedSource 'libigl' '4f0f2dc489c9842d2f7940022d73e24b66baaf25' "include/igl/$file" | Set-Content "$igl/$file" -Encoding utf8
}
cl.exe /nologo /std:c++23 /bigobj /EHsc /utf-8 /Iinclude "/I$eigen" "/I$out/libigl" "/Fo$out/dqs.obj" "/Fe$out/dqs.exe" tools/algebra/dqs_reference.cpp
if ($LASTEXITCODE) {throw 'DQS reference build failed'}
& "$out/dqs.exe"
if ($LASTEXITCODE) {throw 'DQS mismatch'}
