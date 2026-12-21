#Requires -Version 7.2
[CmdletBinding()]
param([string[]]$Lines,[System.Collections.IDictionary]$Programs,[string]$Package)
$ErrorActionPreference='Stop'
if ($Lines[-1] -cne "completed`thardware" -or @($Lines -match '^device\s[0-9a-f]{32}\s').Count -ne 1) {
    throw 'Camera differentiation requires a completed hardware run and device identity'
}
$manifest=Get-Content "$Package/manifest.json" -Raw | ConvertFrom-Json -AsHashtable
$sources=$manifest.results['precise-column/source/camera_diff/compute/main'].spec.inputs
if (!$sources.Count) {throw 'Missing source receipt'}
foreach ($source in $sources.Keys) {
    $file=$source -replace '^source/','shaders/slang/'
    if ($sources[$source] -ne (Get-FileHash "$PSScriptRoot/../../$file").Hash) {throw "Stale input $file"}
}
$expected=[Collections.Generic.Dictionary[string,double]]::new([StringComparer]::Ordinal)
$required=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$modes=@('status','status','xy','xy') + @('Jp')*6 + @('Jk')*8 + @('JVP')*2 + @('VJP')*7 +
    @('pair','D2','D2','Hv','Hv','Hv','C','C','C','dC','dC','dC','loss','square','pair','screen','screen')
foreach ($kind in 'source','ir') {
    $path="precise-column/$kind/camera_diff.spv"
    if (!$Programs[$path] -or $Programs[$path] -ne (Get-FileHash "$Package/$path").Hash) {throw "Artifact mismatch $path"}
    foreach ($n in 0,1,137) {
        $op=if ($n) {'dispatch'} else {'empty'}
        if ("$op`t$path`t$n`t64" -cnotin $Lines) {throw "Missing $op $path $n"}
        if (!$n -and "dispatch`t$path`t0`t64" -cin $Lines) {throw "Unexpected zero dispatch $path"}
        for($i=0;$i -lt $n;$i++) {
            for($j=0;$j -lt $modes.Count;$j++) {
                if ($j -ge 2 -and ($i -in 130,132 -or ($i -eq 131 -and $j -lt 42))) {continue}
                [void]$required.Add("$path/$n/$i/$($modes[$j])/$j")
            }
        }
    }
}
$full=@('status','C','C','C','dC','dC','dC')+@('VJP')*9
foreach ($kind in 'source','ir') {
    $path="precise-column/$kind/camera_full.spv"
    if (!$Programs[$path] -or $Programs[$path] -ne (Get-FileHash "$Package/$path").Hash) {throw "Artifact mismatch $path"}
    foreach ($n in 0,1,22) {
        $op=if ($n) {'dispatch'} else {'empty'}
        if ("$op`t$path`t$n`t64" -cnotin $Lines) {throw "Missing $op $path $n"}
        if (!$n -and "dispatch`t$path`t0`t64" -cin $Lines) {throw "Unexpected zero dispatch $path"}
        for($i=0;$i -lt $n;$i++) {
            for($j=0;$j -lt $full.Count;$j++) {
                if ($i -ge 16 -and $j) {continue}
                [void]$required.Add("$path/$n/$i/$($full[$j])/$j")
            }
        }
    }
}
$records=$required.Count
$maximum=0.0
$worst=''
$invariant=[Globalization.CultureInfo]::InvariantCulture
foreach ($line in $Lines -cmatch '^diff-(expected|result)\s') {
    $p=$line.Split("`t")
    $key=$p[1..5] -join '/'
    if ($p.Count -ne 7 -or !$required.Contains($key)) {throw "Duplicate or unexpected record $key"}
    $value=[double]::Parse($p[6],$invariant)
    if (![double]::IsFinite($value)) {throw "Nonfinite $key"}
    if ($p[0] -ceq 'diff-expected') {
        if (!$expected.TryAdd($key,$value)) {throw "Duplicate reference $key"}
        continue
    }
    if (!$expected.ContainsKey($key)) {throw "Missing prior reference $key"}
    $ref=$expected[$key]
    if ($p[4] -ceq 'status') {
        if ($value -ne $ref) {throw "Status mismatch $key $value != $ref"}
    } else {
        $higher=$p[4] -in 'D2','Hv','C','dC'
        $absolute=if ($higher) {2e-5} else {3e-6}
        $relative=if ($higher) {1e-5} else {4e-6}
        $ratio=[Math]::Abs($value-$ref)/($absolute+$relative*[Math]::Abs($ref))
        if ($ratio -gt 1) {throw "Mismatch $key actual=$value reference=$ref normalized=$ratio"}
        if ($ratio -gt $maximum) {$maximum=$ratio;$worst=$key}
    }
    [void]$required.Remove($key)
}
if ($required.Count) {throw "Missing camera differential $($required | Select-Object -First 1)"}
[ordered]@{records=$records;maxNormalized=$maximum;worst=$worst}
