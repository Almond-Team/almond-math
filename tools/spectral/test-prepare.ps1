#Requires -Version 7.2
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$empty = [IO.Directory]::CreateDirectory("$root/build/spectral/test-$([guid]::NewGuid())").FullName
foreach ($provider in 'VkFFT','pocketfft','MikkTSpace') {
    foreach ($case in 'missing','modified') {
        $message = if ($case -eq 'missing') { 'Missing *prepare.ps1*' } else { '*SHA256 mismatch*' }
        if ($case -eq 'modified') { Set-Content -LiteralPath "$empty/$provider.tar.gz" -Value 'not an archive' }
        try {
            & "$PSScriptRoot/prepare.ps1" -Cache $empty -Names $provider
            throw "Unexpected acceptance of $case $provider"
        } catch {
            if ($_.Exception.Message -notlike $message) { throw }
        }
        Write-Output "$provider $case rejected"
    }
}
