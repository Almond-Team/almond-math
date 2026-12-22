param(
    [string] $Out = 'build/fractal-clients',
    [string] $Profile = 'release-fractal-examples',
    [string[]] $Clients = @('explorer','formula_playground','multidimensional','flame_studio')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$dir = New-Item -ItemType Directory -Force -Path $Out
if (!(Test-Path -LiteralPath "$env:ALMOND_SHADERS/fractal_zoom.spv")) { throw 'Set ALMOND_SHADERS first' }
foreach ($name in $Clients) {
    $exe = (Resolve-Path "$root/build/almond/xmake/profile-$Profile/artifacts/bin/$name.exe").Path
    $work = New-Item -ItemType Directory -Force -Path (Join-Path $dir $name)
    Push-Location $work
    try {
        & $exe --verify > verify.log
        if ($LASTEXITCODE) { throw "$name verification failed" }
        $measure = if ($name -eq 'explorer') {'--burst'} else {'--timings'}
        & $exe $measure actions.txt > timings.log
        if ($LASTEXITCODE) { throw "$name recording failed" }
        $original = (Get-FileHash "$name.ppm").Hash
        $parameters = (Get-FileHash "$name.txt").Hash
        & $exe --replay actions.txt > replay.log
        if ($LASTEXITCODE -or (Get-FileHash "$name.ppm").Hash -ne $original -or
            (Get-FileHash "$name.txt").Hash -ne $parameters) { throw "$name replay mismatch" }
        $frames = @(Get-Content timings.log | Where-Object {$_ -match '^frame '})
        if ($frames.Count -ne 21) { throw "$name missing timing" }
        for ($i=0; $i -lt 21; ++$i) {
            $fields = $frames[$i].Split(' ')
            if ($fields.Length -ne 6 -or $fields[1] -ne "$i" -or [double]$fields[3] -lt [double]$fields[2]) {
                throw "$name invalid timing $i"
            }
        }
        "$name $original"
        Get-Content timings.log | Select-String 'p50=|^stale=' | ForEach-Object {$_.Line}
    } finally { Pop-Location }
}
