#Requires -Version 7.2
[CmdletBinding()]
param([string[]]$Lines,[System.Collections.IDictionary]$Programs,[string]$Package,[string]$ManifestHash)
$ErrorActionPreference='Stop'
$selected=@($Lines -cmatch '^device\s[0-9a-f]{32}\s')
if ($Lines[-1] -cne "completed`thardware" -or $selected.Count -ne 1) {throw 'GS hardware execution missing'}
$manifest=Join-Path $Package manifest.json
if ((Get-FileHash -LiteralPath $manifest).Hash -cne $ManifestHash) {throw 'GS manifest mismatch'}
$m=Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json -AsHashtable
$remaining=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$requests=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$chains=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$programHashes=[ordered]@{}
$timings=[Collections.Generic.List[string]]::new()
foreach ($kind in 'source','ir') {
    foreach ($desc in 'precise-column/splat_layout','precise-row/splat_layout','precise-column/splat_local',
                      'fast-column/splat_local','precise-column/splat_sample','precise-column/splat_view','precise-column/splat_diff') {
        $variant,$name=$desc.Split('/')
        $path="$variant/$kind/$name.spv"
        $record=$m.results["$variant/$kind/$name/compute/main"]
        if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
            $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "GS artifact mismatch $path"}
        $programHashes[$path]=$Programs[$path]
        if ($name -eq 'splat_diff') {
            [void]$requests.Add("request`t$path`t9`t64")
            for ($i=0;$i -lt 9;++$i) {
                for ($v=0;$v -lt 8;++$v) { [void]$remaining.Add("splat-diff-$v`t$i`t$kind") }
            }
        }
        if ($name -eq 'splat_layout') {
            [void]$requests.Add("request`t$path`t2`t64")
            for ($i=0;$i -lt 328;++$i) { [void]$remaining.Add("splat-layout`t$i`t$kind/$variant") }
        }
        if ($name -eq 'splat_local') {
            [void]$requests.Add("request`t$path`t25`t64")
            for ($i=0;$i -lt 25;++$i) {
                for ($v=0;$v -lt 88;++$v) { [void]$remaining.Add("splat-local-$v`t$i`t$kind/$variant") }
            }
        }
    }
    foreach ($n in 0,1,31,32,33,63,64,65,137,257) {
        [void]$chains.Add("$kind`t$n")
        for ($i=0;$i -lt 2*$n;++$i) {
            for ($v=0;$v -lt 12;++$v) { [void]$remaining.Add("splat-eye-$v`t$i`t$kind/$n") }
        }
    }
}
$checks=$remaining.Count
$passes=0
$maximum=@{}
for ($j=0; $j -lt $Lines.Length; ++$j) {
    $line=$Lines[$j]
    if ($line -cmatch '^(request|dispatch)\s.*/splat_') {
        if ($line.StartsWith("request`t")) {
            if (!$requests.Remove($line) -or $Lines[$j+1] -cne $line.Replace('request','dispatch')) {
                throw "Missing or duplicate GS dispatch $line"
            }
            ++$passes
        } elseif ($j -eq 0 -or $Lines[$j-1] -cne $line.Replace('dispatch','request')) {throw "Unexpected GS dispatch $line"}
    }
    if ($line.StartsWith("splat-chain`t")) {
        $p=$line.Split("`t")
        if (!$chains.Remove(($p[1..2] -join "`t"))) {throw "Unexpected GS chain $line"}
        if ($p[2] -ceq '0') {
            if ($p.Count -ne 5 -or $p[3] -cne '0' -or $p[4] -cne 'empty') {throw 'Nonempty GS chain'}
        } else {
            if ($p.Count -ne 11 -or $p[3] -cne '3' -or $p[4] -cne 'guards-ok') {throw "Incomplete GS chain $line"}
            $passes+=3
            $timings.Add($line)
        }
    }
    if ($line.StartsWith("case`tsplat-")) {
        $p=$line.Split("`t")
        if ($p.Count -ne 11 -or $p[-1] -cne 'pass' -or !$remaining.Remove(($p[1..3] -join "`t"))) {
            throw "Invalid or duplicate GS case $line"
        }
        $exact=$p[1] -cmatch '^splat-(layout|(eye|local)-[0-3])$'
        $absolute=if ($exact) {0.0} elseif ($p[1].StartsWith('splat-eye')) {2e-6} else {5e-6}
        $relative=10*$absolute
        if (($p[1].StartsWith('splat-local') -or $p[1].StartsWith('splat-diff')) -and !$exact) { $relative=3e-5 }
        if (($exact -and $p[4] -cne '0') -or (!$exact -and $p[4] -cne '2')) {throw "Invalid GS rule $line"}
        foreach ($index in 7,8) {
            $errorValue=[Math]::Abs([double]$p[$index]-[double]$p[9])
            if (![double]::IsFinite($errorValue) -or $errorValue -gt $absolute+$relative*[Math]::Max(
                    [Math]::Abs([double]$p[$index]),[Math]::Abs([double]$p[9]))) {throw "GS tolerance violated $line"}
        }
        $maximum[$p[1]]=[Math]::Max([double]$maximum[$p[1]],$errorValue)
    }
}
if ($remaining.Count -or $requests.Count -or $chains.Count) {throw "Missing GS evidence ($($remaining.Count) checks, $($requests.Count) modules, $($chains.Count) chains)"}
@{checks=$checks; passes=$passes; device=$selected[0]; manifest=$ManifestHash; programs=$programHashes
  maximumAbsoluteError=$maximum; violations=0; residentMicroseconds=$timings.ToArray()}
