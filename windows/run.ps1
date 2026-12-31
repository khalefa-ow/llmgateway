# Run llmswitchboard straight from this repository, without installing anything: no exe, no startup entry,
# no registry settings. Every llmswitchboard*.yaml profile in -BaseDir starts in this window, with trace search
# on port 3999; Ctrl+C stops them all. Dependencies are set up by uv on the first run (it may take a minute).
#
#   .\windows\run.ps1                          # profiles in the current folder
#   .\windows\run.ps1 -BaseDir C:\trace        # profiles in another folder
#   .\windows\run.ps1 -Profiles llmswitchboard1    # only some profiles (several: -Profiles a,b)
#   .\windows\run.ps1 -Tray                    # the tray icon instead of this window
#
# Each profile logs to <BaseDir>\gateway-data\profiles\<profile>\server.log. A profile whose port is already
# taken (for example by the installed tray) is reported as "port in use by another program".
param(
    [string]$BaseDir = ".",
    [string[]]$Profiles,
    [int]$SearchPort = 3999,
    [switch]$Tray,
    [string]$Extras = "server wandb weave whisper"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required: install it with  powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`"  and open a new window"
}
$base = (Resolve-Path -LiteralPath $BaseDir).Path
$extraArgs = @()
foreach ($extra in ($Extras -split "\s+" | Where-Object { $_ })) { $extraArgs += @("--extra", $extra) }
if ($Tray) { $extraArgs += @("--extra", "tray") }

if ($Tray) {
    $cmd = @("tray", "--base-dir", $base, "--search-port", "$SearchPort")
} else {
    $cmd = @("run", "--base-dir", $base, "--search-port", "$SearchPort")
    foreach ($name in $Profiles) { $cmd += @("--profile", $name) }
}
# `uv run` adds missing packages but never removes any, so other extras already installed stay.
& uv run --project $repo @extraArgs llmswitchboard @cmd
exit $LASTEXITCODE
