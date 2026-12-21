#Requires -Version 7.2
# Prepare the locked package on Windows with a local MSYS2 bash and a suitable CMake.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Bash, [string]$CMakeBin, [switch]$Offline,
      [ValidateSet('debug','release')][string]$Profile='debug')

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
$originalPath = $env:PATH
$originalLibs = $env:LIBS
try {
    if ($CMakeBin) { $env:PATH = "$(Resolve-Path -LiteralPath $CMakeBin);$env:PATH" }
    $shell = (Resolve-Path -LiteralPath $Bash).Path.Replace('\','/')
    $profiles = "build/almond/xmake/profile-$Profile"
    $out = 'build/numerical'
    [void][IO.Directory]::CreateDirectory($out)
    $object = [IO.Path]::GetFullPath("$out/configure_stderr.obj").Replace('\','/')
    if ($object.Contains(' ')) { throw 'Autoconf LIBS requires a workspace path without spaces' }
    $null = almond build project --profile $Profile --target almond-math-numerical-tests --offline
    if ($LASTEXITCODE) { throw 'Cannot prepare host and build profiles' }
    $compiler = (Get-Content "$profiles/host.profile" | Where-Object { $_ -match '^compiler.version=' })
    if ($compiler -eq 'compiler.version=195' -and !(cmake --help | Select-String 'Visual Studio 18 2026')) {
        throw 'Pass -CMakeBin with a CMake that supports Visual Studio 18 2026'
    }
    $arguments = @("-pr:h=$profiles/host.profile","-pr:b=$profiles/build.profile",'--lockfile=conan.lock',
        '--build=missing','-of',"$out/mpfr",'-c:a',"tools.microsoft.bash:path=$shell",
        '-c:a','tools.microsoft.bash:subsystem=msys2')
    if ($Offline) { $arguments += '-nr' }
    conan install --requires=gmp/6.3.0 @arguments
    if ($LASTEXITCODE) { throw 'GMP setup failed' }
    if ($Profile -eq 'debug') {
        clang-cl /nologo /std:c++latest /MDd /c tools/numerical/configure_stderr.cpp "/Fo$object"
        if ($LASTEXITCODE) { throw 'Cannot prepare console diagnostics for Autoconf' }
        # Autoconf places LIBS after the test program. Keep the CRT diagnostic setup out of the library.
        $env:LIBS = "$originalLibs $object".Trim()
    }
    conan install --requires=mpfr/4.2.2 @arguments
    if ($LASTEXITCODE) { throw 'MPFR setup failed' }
}
finally {
    $env:LIBS = $originalLibs
    $env:PATH = $originalPath
    Pop-Location
}
