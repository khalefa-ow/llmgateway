param(
    [string]$Output = "dist"
)

$ErrorActionPreference = "Stop"

# Build on Windows because PyInstaller produces a Windows executable.
uv sync --extra server --extra tray --extra wandb --extra weave --extra standalone
if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }
uv run pyinstaller --noconfirm --clean --onedir --name llmgateway --distpath $Output `
    --paths src `
    --collect-submodules llmgateway `
    --collect-all litellm `
    --collect-all wandb `
    --collect-all weave `
    --hidden-import uvicorn.logging `
    --hidden-import uvicorn.loops.auto `
    --hidden-import uvicorn.protocols.http.auto `
    --hidden-import uvicorn.protocols.websockets.auto `
    --add-data "llmgateway.yaml;." `
    --add-data "policy.yaml;." `
    src/llmgateway/cli.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

$executable = Join-Path $Output "llmgateway\llmgateway.exe"
if (-not (Test-Path -LiteralPath $executable)) { throw "PyInstaller did not create $executable" }

Write-Host "Built $executable"
Write-Host "Copy that folder together with your .env and gateway YAML files."
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "install\install-windows.ps1") -Destination (Join-Path $Output "install-windows.ps1") -Force
Write-Host "Installer: $(Join-Path $Output 'install-windows.ps1')"
