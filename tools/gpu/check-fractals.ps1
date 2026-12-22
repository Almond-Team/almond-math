#Requires -Version 7.2
[CmdletBinding()]
param([string[]]$Lines,[System.Collections.IDictionary]$Programs,[string]$Package,[string]$ManifestHash)
$ErrorActionPreference='Stop'
$selected=@($Lines -cmatch '^device\s[0-9a-f]{32}\s')
if ($Lines[-1] -cne "completed`thardware" -or $selected.Count -ne 1) {throw 'Fractal hardware execution missing'}
$manifest=Join-Path $Package manifest.json
if ((Get-FileHash -LiteralPath $manifest).Hash -cne $ManifestHash) {throw 'Fractal manifest mismatch'}
$m=Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json -AsHashtable
$remaining=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
$requests=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($kind in 'source','ir') {
    $path="precise-column/$kind/fractal_sparse.spv"
    $record=$m.results["precise-column/$kind/fractal_sparse/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($mode in 'combined') {
        [void]$requests.Add("fractal`t$path`t65`t$mode")
        foreach ($i in 0..64) {
            foreach ($c in 0..9) { [void]$remaining.Add("fractal-sparse-$c`t$i`t$kind/$mode") }
        }
    }
    $path="precise-column/$kind/fractal_zoom.spv"
    $record=$m.results["precise-column/$kind/fractal_zoom/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($mode in 'probes') {
        [void]$requests.Add("fractal`t$path`t65`t$mode")
        foreach ($i in 0..64) {
            foreach ($c in 0..7) { [void]$remaining.Add("fractal-zoom-$c`t$i`t$kind/$mode") }
        }
    }
    foreach ($suffix in '','32') {
        $path="precise-column/$kind/fractal_flame$suffix.spv"
        $record=$m.results["precise-column/$kind/fractal_flame$suffix/compute/main"]
        if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
            $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
        foreach ($mode in 'catalogue','global','local','overflow-global','overflow-local') {
            if ($suffix -and $mode -eq 'catalogue') {continue}
            $mode+=$suffix
            [void]$requests.Add("fractal`t$path`t65`t$mode")
            foreach ($i in 0..64) {
                $last=if ($mode -eq 'catalogue') {5} elseif ($i -eq 0) {21} else {15}
                foreach ($c in 0..$last) { [void]$remaining.Add("fractal-flame-$c`t$i`t$kind/$mode") }
            }
        }
    }
    $path="precise-column/$kind/fractal_spatial.spv"
    $record=$m.results["precise-column/$kind/fractal_spatial/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($mode in 'fields') {
        [void]$requests.Add("fractal`t$path`t137`t$mode")
        foreach ($i in 0..136) {
            foreach ($c in 0..15) { [void]$remaining.Add("fractal-spatial-$c`t$i`t$kind/$mode") }
        }
    }
    $path="precise-column/$kind/fractal_algebra.spv"
    $record=$m.results["precise-column/$kind/fractal_algebra/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($mode in 'whole','split') {
        [void]$requests.Add("fractal`t$path`t19`t$mode")
        foreach ($i in 0..18) {
            foreach ($c in 0..23) { [void]$remaining.Add("fractal-algebra-$c`t$i`t$kind/$mode") }
        }
    }
    foreach ($order in 'row','column') {
        $path="precise-$order/$kind/fractal_projection.spv"
        $record=$m.results["precise-$order/$kind/fractal_projection/compute/main"]
        if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
            $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
        foreach ($mode in 'project8','embed8','project4','embed4') {
            [void]$requests.Add("fractal`t$path`t137`t$mode")
            foreach ($i in 0..136) {
                foreach ($c in 0..9) { [void]$remaining.Add("fractal-axis-$c`t$i`t$kind/$order/$mode") }
            }
        }
    }
    $path="precise-column/$kind/fractal_orbit.spv"
    $record=$m.results["precise-column/$kind/fractal_orbit/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($mode in 'whole','split','finished') {
        [void]$requests.Add("fractal`t$path`t65`t$mode")
        $channels=@('id','status','step','calls','x','prev','y','layout')
        $scalars=@('active','overflow')
        if ($mode -eq 'split') { $channels+='same'; $scalars+=@('first','last') }
        foreach ($c in $scalars) { [void]$remaining.Add("fractal-orbit-$c`t0`t$kind/$mode") }
        foreach ($i in 0..64) {
            foreach ($c in $channels) { [void]$remaining.Add("fractal-orbit-$c`t$i`t$kind/$mode") }
        }
        foreach ($i in 0..11) { [void]$remaining.Add("fractal-orbit-bin`t$i`t$kind/$mode") }
    }
    $path="precise-column/$kind/fractal_local.spv"
    $record=$m.results["precise-column/$kind/fractal_local/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    [void]$requests.Add("fractal`t$path`t18")
    [void]$requests.Add("fractal`t$path`t6`tedit")
    foreach ($i in 0..5) {
        foreach ($axis in 'x','y') { [void]$remaining.Add("fractal-edit-$axis`t$i`t$kind") }
    }
    for ($i=0; $i -lt 18; ++$i) {
        foreach ($channel in 'id','version','status','index','derivative','x','y','px','py','dx','dy','min','max') {
            [void]$remaining.Add("fractal-local-$channel`t$i`t$kind")
        }
    }
    $path="precise-column/$kind/variation.spv"
    $record=$m.results["precise-column/$kind/variation/compute/main"]
    if (!$Programs[$path] -or $Programs[$path] -cne $record.hashes['client.spv'] -or
        $Programs[$path] -cne (Get-FileHash -LiteralPath (Join-Path $Package $path)).Hash) {throw "Fractal artifact mismatch $path"}
    foreach ($n in 0,1,31,32,33,63,64,65,137,257) {
        [void]$requests.Add("fractal`t$path`t$n")
        for ($i=0; $i -lt $n; ++$i) {
            foreach ($channel in 'choice','x','y') { [void]$remaining.Add("fractal-$channel`t$i`t$kind/$n") }
        }
    }
}
$count=$remaining.Count
$batches=$requests.Count
for ($j=0; $j -lt $Lines.Length; ++$j) {
    $line=$Lines[$j]
    if ($line.StartsWith("fractal`t")) {
        if (!$requests.Remove($line)) {throw "Unexpected or duplicate fractal request $line"}
        $marker,$file,$n,$mode=$line.Split("`t")
        $op=if ($n -eq '0') {'empty'} else {'dispatch'}
        $group=if ($file -like '*/fractal_flame32.spv') {'32'}else{'64'}
        if ($Lines[$j+1] -cne "request`t$file`t$n`t$group" -or $Lines[$j+2] -cne "$op`t$file`t$n`t$group") {
            throw "Missing fractal execution $line"
        }
    }
    if ($line.StartsWith("case`tfractal-")) {
        $p=$line.Split("`t")
        if ($p.Count -ne 11 -or $p[-1] -cne 'pass' -or !$remaining.Remove(($p[1..3] -join "`t"))) {
            throw "Invalid or duplicate fractal case $line"
        }
    }
}
if ($remaining.Count -or $requests.Count) {throw "Missing fractal evidence ($($requests.Count) requests, $($remaining.Count) checks)"}
@{requests=$batches; checks=$count; device=$selected[0]; manifest=$ManifestHash}
