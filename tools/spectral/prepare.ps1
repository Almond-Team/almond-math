#Requires -Version 7.2
[CmdletBinding()]
param(
    [ValidateSet('VkFFT','pocketfft','MikkTSpace')][string[]]$Names = @('pocketfft','VkFFT','MikkTSpace'),
    [string]$Cache,
    [switch]$Download
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
if (!$Cache) { $Cache = "$root/build/spectral/sources" }
$manifest = Get-Content -LiteralPath "$PSScriptRoot/sources.json" -Raw | ConvertFrom-Json
foreach ($source in $manifest) {
    $name = $source.name
    if ($name -notin $Names) { continue }
    $archive = Join-Path $Cache "$name.tar.gz"
    if (!(Test-Path -LiteralPath $archive -PathType Leaf)) {
        if (!$Download) { throw "Missing $archive. Run tools/spectral/prepare.ps1 -Download -Names $name once." }
        [void][IO.Directory]::CreateDirectory($Cache)
        $url = "https://codeload.github.com/$($source.repository)/tar.gz/$($source.revision)"
        Invoke-WebRequest -Uri $url -OutFile $archive
    }
    if ((Get-FileHash -LiteralPath $archive).Hash -cne $source.sha256) { throw "$name archive SHA256 mismatch" }
    $target = "$root/build/spectral/providers/$name"
    [void][IO.Directory]::CreateDirectory($target)
    $prefix = "$name-$($source.revision)"
    $members = @($source.members | ForEach-Object { "$prefix/$_" })
    tar.exe -xf $archive --strip-components 1 -C $target @members
    if ($LASTEXITCODE) { throw "Cannot extract $name" }
    foreach ($member in $source.members) {
        if (!(Test-Path -LiteralPath "$target/$member")) { throw "$name missing member $member" }
    }
    $notice = Get-FileHash -LiteralPath "$target/$($source.notice)"
    [pscustomobject]@{ Name = $name; Revision = $source.revision; LicenseFile = $source.notice; NoticeSHA256 = $notice.Hash }
}
