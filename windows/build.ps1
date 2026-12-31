# Builds dist\llmswitchboard\llmswitchboard.exe (a folder that runs without Python) and dist\install-windows.ps1.
# Run from anywhere: .\windows\build.ps1 [-Output dist]. -Output is relative to the repository.
param(
    [string]$Output = "dist"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    # Build on Windows because PyInstaller produces a Windows executable.
    uv sync --extra server --extra tray --extra wandb --extra weave --extra proxy --extra whisper --extra standalone
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }
    # Everything about the build (entry point, bundled packages, data files) is in llmswitchboard.spec.
    uv run pyinstaller --noconfirm --clean --distpath $Output --workpath build (Join-Path $PSScriptRoot "llmswitchboard.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    $executable = Join-Path $Output "llmswitchboard\llmswitchboard.exe"
    if (-not (Test-Path -LiteralPath $executable)) { throw "PyInstaller did not create $executable" }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot "install.ps1") -Destination (Join-Path $Output "install-windows.ps1") -Force

    Write-Host "Built $(Resolve-Path -LiteralPath $executable)"
    Write-Host "Installer: $(Resolve-Path -LiteralPath (Join-Path $Output 'install-windows.ps1'))"
    Write-Host "Copy the whole $Output folder; add your .env and gateway YAML files on the target machine."
} finally {
    Pop-Location
}
