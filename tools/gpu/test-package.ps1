#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Dist,[string]$Profile='debug-gpu')
$ErrorActionPreference='Stop'
$tools=& "$PSScriptRoot/check.ps1"
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$work="$env:TEMP/almond-slang-$([guid]::NewGuid().ToString('N'))"
$plan=Import-PowerShellDataFile "$PSScriptRoot/shaders.psd1"
$graphics=Get-Content "$root/examples/shaders/consumer.slang" -Raw
$dist=(Resolve-Path $Dist).Path
foreach ($kind in 'source','ir') {
    $here="$work/$kind"
    [void][IO.Directory]::CreateDirectory($here)
    Copy-Item -LiteralPath "$dist/$kind" -Destination "$here/lib" -Recurse
    Copy-Item -LiteralPath "$root/examples/shaders/external.slang" -Destination "$here/external.slang"
    Push-Location $here
    try {
        $m=Get-Content lib/manifest.json -Raw | ConvertFrom-Json -AsHashtable
        if ($m.kind -ne $kind -or $m.api -ne $plan.Api -or $m.schema -ne 1 -or $m.modules.Count -ne $plan.Modules.Count) {throw "Invalid $kind manifest"}
        if ($kind -eq 'ir'){
            if ($m.toolchain.compiler -ne $tools.SlangVersion -or $m.toolchain.slangc -ne (Get-FileHash $tools.Slangc).Hash) {throw 'Incompatible compiler'}
            foreach ($dll in $m.toolchain.dlls.Keys) {
                if ($m.toolchain.dlls[$dll] -ne (Get-FileHash "$(Split-Path $tools.Slangc)/$dll").Hash) {throw "Incompatible $dll"}
            }
        }
        if (@(Get-ChildItem lib -File -Recurse).Count -ne 1+$plan.Modules.Count) {throw 'Unexpected file'}
        $flags=$m.options
        foreach ($name in $plan.Modules) {
            $item=$m.modules[$name]
            if ((Get-FileHash "lib/$($item.path)").Hash -ne $item.sha256) {throw "Stale module $name"}
        }
        foreach ($name in $plan.Modules + 'all') {
            $modules=if ($name -eq 'all') {$plan.Modules} else {$name}
            $imports=($modules | ForEach-Object {"import almond.math.$($_.Replace('/','.'));"}) -join "`n"
            $client=$graphics.Replace('import almond.math.numeric;', $imports)
            if ('numeric' -notin $modules) {
                $client=$client.Replace('almond::square(v.z)','v.z*v.z').Replace('almond::square(p.x)','p.x*p.x')
            }
            $client + "`n" + '[shader("compute")] [numthreads(1,1,1)] void computeMain() {}' | Set-Content one.slang
            foreach ($stage in 'vertex','fragment','compute') {
                $entry=$stage+'Main'
                & $tools.Slangc one.slang -entry $entry -stage $stage -I lib @flags -o one.spv -depfile one.d -reflection-json one.json
                if ($LASTEXITCODE) {throw "$kind $name $stage"}
                & $tools.Validator --target-env vulkan1.2 one.spv
                if ($LASTEXITCODE) {throw "$kind $name $stage validation"}
                $reflection=Get-Content one.json -Raw | ConvertFrom-Json
                if ($reflection.parameters.Count -or $reflection.entryPoints.Count -ne 1 -or $reflection.entryPoints[0].name -ne $entry) {
                    throw "Unexpected interface $kind $name $stage"
                }
                $inputs=(Get-Content one.d -Raw).Replace('\\','/')
                foreach($module in $modules) {
                    foreach($n in @($module)+$m.modules[$module].dependencies) {
                        if (!$inputs.Contains("lib/$($m.modules[$n].path)")) {throw "Missing import $n"}
                    }
                }
            }
        }
        foreach($size in 32,64){
            $binding=if ($size -eq 32) {3} else {5}
            & $tools.Slangc external.slang -I lib @flags -stage compute -entry main "-DFIRST=$binding" "-DSECOND=$($binding+1)" "-DGROUP=$size" -o "external$size.spv" -depfile "external$size.d"
            if ($LASTEXITCODE) {throw "Client $size $kind"}
            & $tools.Validator --target-env vulkan1.2 "external$size.spv"
            if ($LASTEXITCODE) {throw "Invalid $size $kind"}
        }
    } finally { Pop-Location }
}
& "$root/build/almond/xmake/profile-$Profile/artifacts/bin/almond-math-gpu-tests.exe" $work --external
if ($LASTEXITCODE) {throw 'External execution failed'}
"External applications passed in $work"
