#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Package)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$dir="$root/build/spectral"
$shaders=(Resolve-Path $Package).Path
& "$PSScriptRoot/check-vkfft.ps1"
$files=[ordered]@{}
function Add-Source([string]$File) {
    $file=(Resolve-Path -LiteralPath $File).Path
    $relative=[IO.Path]::GetRelativePath($root,$file).Replace('\','/')
    if ($relative -notmatch '^(include/almond/math/|src/|tools/spectral/portable/|tests/|examples/)') {throw $relative}
    if ($files.Contains($relative)) {return}
    $files[$relative]=$file
    foreach($line in [IO.File]::ReadLines($file)) {
        if ($line -notmatch '^\s*#\s*include\s+"([^"]+)"') {continue}
        $name=$Matches[1]
        $parent=Split-Path $file
        if (Test-Path -LiteralPath "$parent/$name") {Add-Source "$parent/$name"}
        else {Add-Source "$root/include/$name"}
    }
}
foreach($file in 'tools/spectral/portable/main.cpp','tools/spectral/portable/report.py','tools/spectral/portable/run.sh',
        'tests/gpu/host.cpp','tests/gpu/fft_host.cpp','tests/gpu/fft_matrix.cpp','tests/comparison/vkfft.cpp',
        'tests/comparison/pocketfft.cpp','src/interop/spirv/inspect.cpp','src/interop/spirv/validate.cpp',
        'src/spectral/device_fft.cpp','src/spectral/fft_layout.cpp','src/spectral/fft_line.cpp',
        'src/spectral/dft.cpp','src/spectral/fourier.cpp','src/spectral/device_factors.cpp') {Add-Source "$root/$file"}
foreach ($name in 'fft_blocks','fft_wide','fft_short','fft_transfer') {
    $path="precise-column/ir/$name.spv"
    $files[$path]="$shaders/$path"
}
$files['providers/VkFFT/LICENSE']="$dir/providers/VkFFT/LICENSE"
foreach ($file in Get-ChildItem "$dir/providers/VkFFT/vkFFT" -Filter '*.h' -File -Recurse) {
    $files[[IO.Path]::GetRelativePath($dir,$file.FullName).Replace('\','/')]=$file.FullName
}
foreach ($file in 'LICENSE.md','pocketfft_hdronly.h') {$files["providers/pocketfft/$file"]="$dir/providers/pocketfft/$file"}
$zip="$dir/almond-fft-$(Split-Path $shaders -Leaf)-$([guid]::NewGuid().ToString("N").Substring(0,6)).zip"
$archive=[IO.Compression.ZipFile]::Open($zip,'Create')
try {
    $sums=foreach ($path in $files.Keys) {
        $p=$files[$path]
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,$p,$path)
        "$((Get-FileHash -LiteralPath $p).Hash.ToLowerInvariant())  $path"
    }
    $writer=[IO.StreamWriter]::new($archive.CreateEntry('SHA256SUMS').Open())
    try {$writer.Write(($sums -join "`n")+"`n")} finally {$writer.Dispose()}
} finally {$archive.Dispose()}
Get-FileHash $zip | Format-List Path,Hash
