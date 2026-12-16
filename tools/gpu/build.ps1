#Requires -Version 7.2
[CmdletBinding()]
param(
    [string]$Root = (Resolve-Path "$PSScriptRoot/../..").Path,
    [string]$Out = "$Root/build/gpu",
    [string]$Slangc,
    [switch]$UseUserEnvironment,
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
$Out = [IO.Path]::GetFullPath($Out, $PWD.Path)
$Root = (Resolve-Path $Root).Path
$plan = Import-PowerShellDataFile "$PSScriptRoot/shaders.psd1"
$tools = & "$PSScriptRoot/check.ps1" -Slangc $Slangc -UseUserEnvironment:$UseUserEnvironment
function Get-Digest([string]$File) { (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash }
function Get-Key($Data) {
    $s = ConvertTo-Json -InputObject $Data -Depth 30 -Compress
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($s)))
}
function Write-Manifest([string]$File, $Data) {
    $tmp = "$File.$([guid]::NewGuid()).tmp"
    [IO.File]::WriteAllText($tmp, (ConvertTo-Json -InputObject $Data -Depth 30))
    [IO.File]::Move($tmp,$File,$true)
}
function Copy-Input([string]$File,[string]$To) {
    [void][IO.Directory]::CreateDirectory((Split-Path $To))
    [IO.File]::Copy($File,$To,$true)
}
function Invoke-Tool($Exe, $Options) {
    $log = & $Exe @Options 2>&1
    if ($LASTEXITCODE) { throw "$id ($LASTEXITCODE) $($log -join [Environment]::NewLine)" }
    $log | Where-Object { "$_" -notmatch 'E00088' } | ForEach-Object { Write-Verbose "$_" }
}
function Get-Imports($File) {
    foreach ($m in [regex]::Matches([IO.File]::ReadAllText($File),'(?m)^\s*import\s+almond\.math\.([\w.]+)\s*;')) {
        $m.Groups[1].Value.Replace('.','/')
    }
}
function Get-Artifact($id,$file,$inputs,$flags,$program) {
    $graph = [ordered]@{}
    foreach ($path in $inputs.Keys) {
        if ($path -match 'almond/math/(.+)\.slang-module$') {
            $graph[$Matches[1]] = $closures[$Matches[1]]
        }
    }
    $spec = [ordered]@{ graph=$graph; tools=$toolId; api=$plan.Api; id=$id; file=$file; inputs=$inputs; options=$flags }
    $key = Get-Key $spec
    $dir = "$Out/cache/$($tools.SlangVersion)/$id/$key"
    $target = if ($program) {'client.spv'} else {'library.slang-module'}
    $files = @($target,'inputs.d')
    if ($program) { $files += 'reflection.json' }
    $old = "$dir/receipt.json"
    if (!$Rebuild -and [IO.File]::Exists($old)) {
        $prev = Get-Content -Raw -LiteralPath $old | ConvertFrom-Json -AsHashtable
        $ok = $prev.key -eq $key
        foreach ($f in $files) {
            if (![IO.File]::Exists("$dir/$f") -or $prev.hashes[$f] -ne (Get-Digest "$dir/$f")) { $ok=$false }
        }
        if ($ok) { $stats.Hits++; return $prev }
    }
    [void][IO.Directory]::CreateDirectory($dir)
    $argsList = @($file) + $flags + @('-o',"$dir/$target",'-depfile',"$dir/inputs.d")
    if ($program) { $argsList += @('-reflection-json',"$dir/reflection.json") }
    Invoke-Tool $tools.Slangc $argsList
    $deps = [IO.File]::ReadAllText("$dir/inputs.d").Replace('\\','/').Replace('\ ',' ')
    foreach ($p in $inputs.Keys) {
        if (!$deps.Contains($p)) { throw "$id missing actual dependency $p in $deps" }
    }
    if ($program) {
        try { Invoke-Tool $tools.Validator @('--target-env','vulkan1.2',"$dir/$target") }
        catch {
            & "$($tools.Sdk)/Bin/spirv-dis.exe" "$dir/$target" -o "$dir/failure.spvasm"
            throw
        }
        $reflect = Get-Content "$dir/reflection.json" -Raw | ConvertFrom-Json
        if ($reflect.entryPoints.Count -ne 1 -or $reflect.entryPoints[0].name -ne $program.Entry) { throw "$id entry" }
        if ($program.Stage -ne 'compute' -and $reflect.parameters.Count) { throw "$id unexpected parameters" }
    }
    $hashes = [ordered]@{}
    foreach ($f in $files) { $hashes[$f] = Get-Digest "$dir/$f" }
    $receipt = [ordered]@{ key=$key; spec=$spec; hashes=$hashes; artifact=[IO.Path]::GetRelativePath($Out,"$dir/$target") }
    Write-Manifest $old $receipt
    $stats.Compiled++
    $receipt
}
$bin = Split-Path $tools.Slangc
$binaries = [ordered]@{}
foreach ($f in (Get-ChildItem "$bin/*.dll" | Sort-Object Name)) { $binaries[$f.Name]=Get-Digest $f.FullName }
$identity = [ordered]@{ compiler=$tools.SlangVersion; slangc=Get-Digest $tools.Slangc; dlls=$binaries
    validator=$tools.ValidatorVersion; spirvVal=Get-Digest $tools.Validator; environment='vulkan1.2' }
$toolId = Get-Key $identity
$stats = @{Hits=0; Compiled=0}
$run = [guid]::NewGuid().ToString('N')
$stage = "$Out/runs/$run"
[void][IO.Directory]::CreateDirectory($stage)
$receipts = [ordered]@{}
$source = 'source/almond/math'
$closures = @{}
foreach ($n in $plan.Modules) {
    $f = "$source/$n.slang"
    Copy-Input "$Root/shaders/slang/almond/math/$n.slang" "$stage/$f"
    $closure = [ordered]@{}
    foreach ($dep in (Get-Imports "$stage/$f")) {
        if (!$closures.ContainsKey($dep)) { throw "Missing or out-of-order import $dep in $f" }
        foreach ($k in $closures[$dep].Keys) { $closure[$k]=$closures[$dep][$k] }
    }
    $closure[$n]=Get-Digest "$stage/$f"
    $closures[$n]=$closure
}
Push-Location $stage
try {
    foreach ($variant in $plan.Variants) {
        $fp,$major = $variant.Split('-')
        $common = @('-fp-mode',$fp,"-matrix-layout-$major-major")
        $ir = "$variant/ir"
        $inputs = @{}
        foreach ($n in $plan.Modules) {
            $f = "$source/$n.slang"
            $id = "$variant/modules/$n"
            $deps = [ordered]@{}
            $deps[$f]=$closures[$n][$n]
            foreach ($k in $closures[$n].Keys) {
                if ($k -ne $n) { $deps["$ir/almond/math/$k.slang-module"]=$inputs[$k] }
            }
            $r = Get-Artifact $id $f $deps @("-matrix-layout-$major-major",'-I',$ir,'-module-name',"almond/math/$n") $null
            $dest = "$ir/almond/math/$n.slang-module"
            Copy-Input "$Out/$($r.artifact)" "$stage/$dest"
            $inputs[$n]=$r.hashes['library.slang-module']
            $receipts[$id]=$r
        }
        foreach ($client in $plan.Programs) {
            if ($client.Variants -and $variant -notin $client.Variants) { continue }
            $f = $client.File
            Copy-Input "$Root/$f" "$stage/$f"
            foreach ($kind in 'source','ir') {
                $include = if ($kind -eq 'source') {'source'} else {$ir}
                $deps = [ordered]@{}
                $deps[$f]=Get-Digest "$stage/$f"
                foreach ($dep in (Get-Imports "$stage/$f")) {
                    if (!$closures.ContainsKey($dep)) { throw "Unknown $dep" }
                    foreach ($k in $closures[$dep].Keys) {
                        if ($kind -eq 'source') { $deps["$source/$k.slang"]=$closures[$dep][$k] }
                        else { $deps["$ir/almond/math/$k.slang-module"]=$inputs[$k] }
                    }
                }
                $id = "$variant/$kind/$($client.Name)/$($client.Stage)/$($client.Entry)"
                $flags = $common + @('-I',$include,'-target','spirv','-profile','spirv_1_5','-emit-spirv-directly',
                    '-stage',$client.Stage,'-entry',$client.Entry)
                foreach ($d in $client.Defines) { $flags += "-D$d" }
                $r = Get-Artifact $id $f $deps $flags $client
                Copy-Input "$Out/$($r.artifact)" "$stage/$variant/$kind/$($client.Name).spv"
                $receipts[$id]=$r
            }
        }
    }
    $manifest = [ordered]@{ api=$plan.Api; toolchain=$identity; toolId=$toolId; results=$receipts }
    Write-Manifest "$stage/manifest.json" $manifest
    Write-Manifest "$Out/current.json" @{run=$run; manifest=Get-Digest "$stage/manifest.json"}
    [pscustomobject]@{ Path=$stage; Hits=$stats.Hits; Compiled=$stats.Compiled }
} finally { Pop-Location }
