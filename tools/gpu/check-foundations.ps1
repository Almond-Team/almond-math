[CmdletBinding()]
param([string[]]$Lines)
$ErrorActionPreference='Stop'
$requests=@($Lines -match '^(empty|dispatch)\s.*(volume|foundations)\.spv\s')
$inputs=@($Lines -match '^local-input\s')
$errors=@($Lines -match '^volume-error\s')
$total=0
foreach ($kind in 'source','ir') {
    foreach ($n in 0,1,63,64,65,137) {
        $op=if ($n) {'dispatch'} else {'empty'}
        foreach ($name in 'foundations','volume') {
            $expected="$op`tprecise-column/$kind/$name.spv`t$n`t64"
            $copies=if ($name -eq 'volume') {2} else {1}
            if (@($requests -eq $expected).Count -ne $copies) {throw "Missing or duplicate $expected"}
        }
        $rows=@($inputs -match "^local-input`t$kind`t$n`t")
        if ($rows.Count -ne $n) {throw "Incomplete inputs $kind $n"}
        for ($i=0;$i -lt $n;$i++) {
            $parts=$rows[$i].Split("`t")
            $status=if ($i+1 -eq $n) {'12'} else {'0'}
            if ($parts.Count -ne 18 -or $parts[3] -ne "$i" -or $parts[-1] -ne $status) {throw "Invalid row $kind $n $i"}
        }
        foreach ($format in 'F16','BF16') {
            $v=@($errors -match "^volume-error`t$kind`t$n`t$format`t")
            if ($v.Count -ne 1 -or $v[0].Split("`t").Count -ne 12) {throw "Incomplete volume $kind $n $format"}
        }
        $total+=$n
    }
}
$cases=@($Lines -match '^case\s(local-\d+|volume-[a-z0-9-]+)\s')
if ($cases.Count -ne 26*$total -or @($cases -notmatch '\spass$').Count) {throw 'Incomplete numerical cases'}
@{ inputs=$total; checks=$cases.Count; volume=$errors; requests=$requests.Count }
