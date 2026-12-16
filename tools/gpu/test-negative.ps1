#Requires -Version 7.2
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$compiler=(& "$PSScriptRoot/check.ps1").Slangc
$out="$root/build/gpu/negative"
[void][IO.Directory]::CreateDirectory($out)
foreach ($file in (Get-ChildItem "$root/tests/gpu/negative/*.slang")) {
    $log=& $compiler $file.FullName -I "$root/shaders/slang" -target spirv -profile spirv_1_5 -stage compute -entry main -o "$out/$($file.BaseName).spv" 2>&1 | Out-String
    if (!$LASTEXITCODE -or $log -notmatch 'error\[E(3|4)\d+\]' -or $log -notmatch 'let invalid =' -or $log -match 'cannot open file|undefined identifier') {throw "$file $log"}
    "Rejected $($file.Name) as intended"
}
