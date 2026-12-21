$ErrorActionPreference='Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    $out='build/geometric/central'
    New-Item -ItemType Directory -Force $out | Out-Null
    $manifest = Get-Content 'build/almond/xmake/profile-debug-eigen/conan-graph.json' -Raw
    $eigen = ([regex]::Match($manifest, '"([^"]+?include[\\\\/]+eigen3)"').Value | ConvertFrom-Json)
    if (!$eigen -or !(Test-Path "$eigen/Eigen/Core")) { throw 'Run debug-eigen first' }
    $sources=@(
        'surface/surface_mesh','surface/manifold_surface_mesh','surface/base_geometry_interface',
        'surface/intrinsic_geometry_interface','surface/extrinsic_geometry_interface',
        'surface/embedded_geometry_interface','surface/edge_length_geometry','surface/vertex_position_geometry',
        'surface/heat_method_distance','surface/surface_point','surface/intrinsic_mollification',
        'surface/simple_idt','surface/tufted_laplacian','numerical/linear_algebra_utilities',
        'numerical/linear_solvers','numerical/positive_definite_solvers','utilities/utilities',
        'utilities/elementary_geometry','utilities/disjoint_sets'
    )
    $objects=@()
    foreach ($src in $sources) {
        $path="REFERENCE/geometry-central/src/$src.cpp"
        $obj="$out/"+[IO.Path]::GetFileName($src)+'.obj'
        $objects+=$obj
        if ((Test-Path $obj) -and (Get-Item $obj).LastWriteTime -gt (Get-Item $path).LastWriteTime) {continue}
        clang++ -std=c++17 -O1 -ffunction-sections -DNOMINMAX -D_USE_MATH_DEFINES -D_CRT_SECURE_NO_WARNINGS "-I$eigen" -IREFERENCE/geometry-central/include -c $path -o $obj
        if ($LASTEXITCODE) {throw "Geometry Central failed for $src"}
    }
    llvm-lib "/out:$out/central.lib" @objects
    if ($LASTEXITCODE) {throw 'Failed to build reference archive'}
} finally {
    Pop-Location
}
