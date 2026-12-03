$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($env:OS -ne 'Windows_NT' -or
    [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64') {
    throw 'Run this build on Windows x64.'
}

function Invoke-Native {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program $($Arguments -join ' ') exited with code $LASTEXITCODE."
    }
}

$repoRoot = Join-Path $PSScriptRoot '..\..'
Push-Location -LiteralPath $repoRoot
$previousSmoke = $env:VERTEBRATE_BUILD_SMOKE
$previousCache = $env:PYINSTALLER_CONFIG_DIR
try {
    $python = '.\.venv-build\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        Invoke-Native 'py' @('-3.12', '-m', 'venv', '.venv-build')
    }
    Invoke-Native $python @('-c', "import platform, struct, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and platform.machine().upper() == 'AMD64' and struct.calcsize('P') == 8 else 'The build environment requires Windows x64 Python 3.12.')")

    $buildDir = 'packaging\build'
    $licenses = Join-Path $buildDir 'licenses'
    $distDir = 'dist\windows'
    $bundle = Join-Path $distDir 'Vertebrate'
    $smoke = Join-Path $bundle 'vertebrate-smoke.exe'
    $zip = 'dist\Vertebrate-win-x64-0.1.0.zip'

    Invoke-Native $python @('-m', 'pip', 'install', '-r', 'packaging\windows\requirements-build-win.txt')
    Invoke-Native $python @('-m', 'pip', 'check')
    Invoke-Native $python @('-c', "import sys, torch; sys.exit(0 if torch.version.cuda is None and not torch.cuda.is_available() else 'A CPU-only PyTorch build is required.')")
    Invoke-Native $python @('packaging\scripts\verify_weights.py', '--weights', 'models\yolo11n-pose.pt')
    if (Test-Path -LiteralPath $licenses) {
        Remove-Item -LiteralPath $licenses -Recurse -Force
    }
    Invoke-Native $python @('packaging\scripts\collect_licenses.py', '--out', $licenses)

    $env:VERTEBRATE_BUILD_SMOKE = '1'
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $PWD.Path "$buildDir\pyinstaller-cache-win"
    Invoke-Native $python @(
        '-m', 'PyInstaller', '--noconfirm', '--clean', '--workpath', "$buildDir\windows",
        '--distpath', $distDir, 'packaging\windows\vertebrate-win.spec'
    )

    Copy-Item -LiteralPath @('LICENSE', 'THIRD_PARTY_NOTICES.md', 'packaging\README-FIRST.txt') -Destination $bundle
    $bundleCheck = @('packaging\scripts\check_bundle.py', $bundle, '--max-mb', '1000', '--platform', 'windows')
    Invoke-Native $python $bundleCheck
    Invoke-Native (Join-Path $PWD.Path $smoke) @()
    Remove-Item -LiteralPath $smoke
    Invoke-Native $python $bundleCheck

    Compress-Archive -LiteralPath $bundle -DestinationPath $zip -Force
    $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    $checksum = "$hash  $(Split-Path -Leaf $zip)"
    Set-Content -LiteralPath "$zip.sha256" -Value $checksum -Encoding Ascii
    Write-Output $checksum
    Invoke-Native $python @('packaging\scripts\update_checksums.py', 'dist')
    Write-Output ('ZIP size: {0:F3} MB' -f ((Get-Item -LiteralPath $zip).Length / 1000000))
} finally {
    $env:VERTEBRATE_BUILD_SMOKE = $previousSmoke
    $env:PYINSTALLER_CONFIG_DIR = $previousCache
    Pop-Location
}
