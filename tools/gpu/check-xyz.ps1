#Requires -Version 7.2
[CmdletBinding()]
param([string[]]$Lines,[string]$ExpectedHash,[string]$ActualHash,[switch]$NoTimestamps)
$ErrorActionPreference='Stop'
if ($ExpectedHash -notmatch '^[0-9a-f]{64}$' -or $ExpectedHash -ne $ActualHash) {throw 'XYZ shader hash mismatch'}
if ($Lines[-1] -cne "completed`txyz" -or @($Lines -match '^completed\s').Count -ne 1) {throw 'XYZ incomplete log'}
if (@($Lines -match '^device\s[0-9a-f]{32}\s').Count -ne 1) {throw 'XYZ device identity'}
if ($Lines -match '\s+fail$') {throw 'XYZ value mismatch'}
$required=[Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
foreach ($n in 1,63,64,65,257,1024,65536) {
    foreach ($k in 1,2,3,8) {
        $mode=if ($k -eq 1) {'prepared'} else {'resident'}
        [void]$required.Add("$mode/$n/$k")
        [void]$required.Add("exchange/$n/$k")
    }
}
foreach ($line in ($Lines -match '^xyz\s')) {
    $parts=$line.Split("`t")
    $key=($parts[1..3] -join '/')
    if (!$required.Remove($key)) {throw "XYZ unexpected or duplicate $key"}
    if ($parts.Length -ne 11 -or $parts[8] -cne 'no-separate-copy' -or
        $parts[9] -cne 'precise-column/ir/measure_xyz.spv' -or $parts[10] -cne 'pass') {throw "XYZ invalid row $key"}
    if ($NoTimestamps -and $parts[7] -cne 'unavailable') {throw "XYZ unexpected timestamp $key"}
    foreach ($i in 4..7) {
        if ($i -eq 7 -and $parts[$i] -ceq 'unavailable') {continue}
        $value=[double]::Parse($parts[$i],[Globalization.NumberStyles]::Float,[Globalization.CultureInfo]::InvariantCulture)
        if (![double]::IsFinite($value) -or $value -lt 0) {throw "XYZ invalid time $key"}
    }
}
if ($required.Count) {throw "XYZ missing $($required -join ', ')"}
