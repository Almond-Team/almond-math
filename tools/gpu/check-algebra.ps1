#Requires -Version 7.2
param([string[]]$Lines,[System.Collections.IDictionary]$Programs,[string]$Package,[string]$ManifestHash,[string]$Device)
$ErrorActionPreference='Stop'
$selected=@($Lines -cmatch '^device\s[0-9a-f]{32}\s')
if ($Lines[-1] -cne "completed`thardware" -or $selected.Count -ne 1 -or $selected[0] -cne $Device) {
    throw 'Missing hardware completion or device mismatch'
}
if ((Get-FileHash "$Package/manifest.json").Hash -cne $ManifestHash) {throw 'Stale algebra manifest'}
$m=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
$blocks=[ordered]@{
    layout=80; actions=33; 'left-status'=1; 'left-vjp'=6; 'right-vjp'=6; 'left-jvp'=2; 'right-jvp'=2
    'left-update'=2; 'right-update'=2; 'left-position'=3; 'right-position'=3; pairing=3; skin=17
}
$required=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$dispatch=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($variant in 'precise-column','precise-row') {
    foreach ($kind in 'source','ir') {
        $path="$variant/$kind/algebra.spv"
        $record=$m.results["$variant/$kind/algebra/compute/main"]
        if (!$Programs[$path] -or $Programs[$path] -cne (Get-FileHash "$Package/$path").Hash -or
            $record.hashes['client.spv'] -cne $Programs[$path]) {throw "Artifact mismatch $path"}
        $sources=$record.spec.inputs
        if (!$sources.Count) {throw "Missing inputs $path"}
        foreach ($file in $sources.Keys) {
            $inputPath=if ($file -match '\.slang-module$') {"$Package/$file"} else {
                $rel=$file -replace '^source/','shaders/slang/'
                "$PSScriptRoot/../../$rel"
            }
            if ((Get-FileHash -LiteralPath $inputPath).Hash -cne $sources[$file]) {throw "Stale algebra input $file"}
        }
        foreach ($n in 0,1,63,64,65,137) {
            $op=if ($n) {'dispatch'} else {'empty'}
            [void]$dispatch.Add("$op`t$path`t$n`t64")
            [void]$dispatch.Add("request`t$path`t$n`t64")
            for ($i=0;$i -lt $n;++$i) {
                foreach ($name in $blocks.Keys) { [void]$required.Add("$path/$n/$i/$name") }
            }
        }
    }
}
foreach ($line in $Lines -cmatch '^(request|empty|dispatch)\s\S+/algebra\.spv\s') {
    if (!$dispatch.Remove($line)) {throw "Unexpected dispatch $line"}
}
if($dispatch.Count){throw "Missing dispatch $($dispatch | Select-Object -First 1)"}
$pending=[Collections.Generic.Dictionary[string,string[]]]::new([StringComparer]::Ordinal)
$maximum=0.0
$worst=''
$records=$required.Count
$components=0
$invariant=[Globalization.CultureInfo]::InvariantCulture
foreach ($line in $Lines -cmatch '^algebra-') {
    $parts=$line.Split("`t")
    if ($parts.Length -lt 6) {throw 'Malformed algebra row'}
    $key=$parts[1..4] -join '/'
    $name=$parts[4]
    if (!$required.Contains($key) -or $parts.Length -ne 5+$blocks[$name]) {throw "Duplicate or unexpected algebra row $key"}
    if ($parts[0] -ceq 'algebra-expected') {
        if (!$pending.TryAdd($key,$parts)) {throw "Duplicate reference $key"}
        continue
    }
    if ($parts[0] -cne 'algebra-result' -or !$pending.ContainsKey($key)) {throw "Missing algebra reference $key"}
    $expected=$pending[$key]
    for ($j=0;$j -lt $blocks[$name];++$j) {
        $x=[double]::Parse($parts[5+$j],$invariant)
        $y=[double]::Parse($expected[5+$j],$invariant)
        if (![double]::IsFinite($x) -or ![double]::IsFinite($y)) {throw "Nonfinite $key/$j"}
        $exact=$name -in 'layout','left-status' -or ($name -eq 'pairing' -and $j -eq 2) -or ($name -eq 'skin' -and $j -lt 3)
        $ratio=[Math]::Abs($x-$y)/(1e-5+4e-6*[Math]::Abs($y))
        if (($exact -and $x -ne $y) -or $ratio -gt 1) {throw "Mismatch $key/$j actual=$x reference=$y"}
        if ($ratio -gt $maximum) {$maximum=$ratio;$worst="$key/$j"}
        ++$components
    }
    [void]$pending.Remove($key)
    [void]$required.Remove($key)
}
if ($required.Count) {throw "Missing algebra result $($required | Select-Object -First 1)"}
[ordered]@{records=$records; components=$components; maxNormalized=$maximum; worst=$worst; device=$Device; manifest=$ManifestHash}
