# Export pinned headers without changing the source repositories.
param(
    [Parameter(Mandatory)][string]$Autodiff,
    [Parameter(Mandatory)][string]$Ceres
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '../../build/ad'
[void][IO.Directory]::CreateDirectory($root)

function Export-MathProvider([string]$Name, [string]$Checkout, [string]$Revision, [string]$Tree) {
    if (-not (Test-Path -LiteralPath $Checkout -PathType Container)) {
        throw "$Name comparison unavailable. Missing source directory $Checkout"
    }
    $repo = (Resolve-Path -LiteralPath $Checkout).Path.Replace('\','/')
    $target = Join-Path $root "$Name-$Revision"
    $archive = "$target.zip"
    git -c "safe.directory=$repo" -C $repo archive --format=zip "--output=$archive" $Revision -- $Tree
    if ($LASTEXITCODE) { throw "$Name comparison requires $Revision" }
    Expand-Archive -LiteralPath $archive -DestinationPath $target -Force
    Write-Output "$Name $Revision"
}

Export-MathProvider 'autodiff' $Autodiff 'b0a4feff5b2a61262e94305452ac53369fe35e75' 'autodiff'
Export-MathProvider 'ceres' $Ceres 'b9ed99694a5604fe36ce501950ddf113f81913a8' 'include/ceres'
