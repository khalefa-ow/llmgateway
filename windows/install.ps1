param(
    [string]$SourceDir,
    [string]$InstallDir,
    [string]$ConfigDir = "C:\trace",
    [switch]$NoService
)

$ErrorActionPreference = "Stop"
$registryPath = "HKCU:\Software\llmswitchboard"

function Read-Remembered([string]$name) {
    # The second key is the project's old name.
    foreach ($path in $registryPath, "HKCU:\Software\llmgateway") {
        try { return (Get-ItemProperty -Path $path -Name $name -ErrorAction Stop).$name } catch { }
    }
    return $null
}

if (-not $SourceDir) {
    # Next to the build (dist\install-windows.ps1), or windows\install.ps1 in the repository.
    $SourceDir = Join-Path $PSScriptRoot "llmswitchboard"
    if (-not (Test-Path -LiteralPath $SourceDir)) {
        $SourceDir = Join-Path (Split-Path -Parent $PSScriptRoot) "dist\llmswitchboard"
    }
}
if (-not $InstallDir) {
    $InstallDir = Read-Remembered "InstallDir"
    if (-not $InstallDir) { $InstallDir = Join-Path $env:LOCALAPPDATA "llmswitchboard" }
}
if (-not $PSBoundParameters.ContainsKey("ConfigDir")) {
    $rememberedConfig = Read-Remembered "ConfigDir"
    if ($rememberedConfig) { $ConfigDir = $rememberedConfig }
}

$source = (Resolve-Path -LiteralPath $SourceDir).Path
$install = [IO.Path]::GetFullPath($InstallDir)
$config = [IO.Path]::GetFullPath($ConfigDir)
$executable = Join-Path $source "llmswitchboard.exe"
if (-not (Test-Path -LiteralPath $executable)) {
    throw "Gateway executable not found: $executable. Run windows\build.ps1 first."
}

New-Item -ItemType Directory -Force -Path $install | Out-Null
Copy-Item -Path (Join-Path $source "*") -Destination $install -Recurse -Force
New-Item -ItemType Directory -Force -Path $config | Out-Null
New-Item -ItemType Directory -Force -Path $registryPath | Out-Null
Set-ItemProperty -Path $registryPath -Name InstallDir -Value $install
Set-ItemProperty -Path $registryPath -Name Executable -Value (Join-Path $install "llmswitchboard.exe")
Set-ItemProperty -Path $registryPath -Name ConfigDir -Value $config

Write-Host "Installed llmswitchboard to $install"
Write-Host "Remembered configuration folder: $config"

if (-not $NoService) {
    $profiles = @(Get-ChildItem -LiteralPath $config -Filter "llm*.yaml" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^(llmswitchboard|llmgateway)' })
    if ($profiles.Count -gt 0) {
        & (Join-Path $install "llmswitchboard.exe") service install --base-dir $config --env-file .env
        if ($LASTEXITCODE -ne 0) { throw "Could not install the gateway startup service" }
        Write-Host "Gateway service installed and started for $config"
    } else {
        Write-Warning "No llmswitchboard*.yaml profiles found in $config; files were installed but startup was not registered."
    }
} else {
    Write-Host "Service registration skipped (-NoService)."
}
