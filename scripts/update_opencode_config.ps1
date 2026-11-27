<#
.SYNOPSIS
    Point OpenCode at the local WePocketModel API.

.DESCRIPTION
    PowerShell 5.1 compatible. Reads the repository template, replaces
    __WSL_IP__ with the current WSL IPv4 address, backs up any existing global
    OpenCode configuration, merges the wepm provider, and writes
    ~/.config/opencode/opencode.json. Existing unrelated keys are preserved.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\update_opencode_config.ps1
    powershell -ExecutionPolicy Bypass -File scripts\update_opencode_config.ps1 -BaseURL http://127.0.0.1:8000/v1
#>
param(
    [string]$BaseURL,
    [string]$TemplatePath = (Join-Path $PSScriptRoot "..\configs\opencode.wepocketmodel.json"),
    [string]$ConfigPath = (Join-Path $HOME ".config\opencode\opencode.json")
)

$ErrorActionPreference = "Stop"

if (-not $BaseURL) {
    $ip = (wsl -d Ubuntu-24.04 -- bash -lc "hostname -I | awk '{print `$1}'").Trim()
    if (-not $ip) { throw "Could not determine the WSL IP address. Is Ubuntu-24.04 running?" }
    $BaseURL = "http://${ip}:8000/v1"
}

$templateText = Get-Content -LiteralPath $TemplatePath -Raw
$template = $templateText | ConvertFrom-Json
$template.providers.wepocket.settings.baseURL = $BaseURL

$configDir = Split-Path -Parent $ConfigPath
New-Item -ItemType Directory -Force -Path $configDir | Out-Null

$config = $null
if (Test-Path -LiteralPath $ConfigPath) {
    try {
        $config = Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
    } catch {
        throw ("The existing config is not strict JSON (JSONC comments are not supported). " +
            "Convert $ConfigPath to strict JSON or merge manually. No changes were written.")
    }
    $backup = "$ConfigPath.bak-$(Get-Date -Format yyyyMMddHHmmss)"
    Copy-Item -LiteralPath $ConfigPath -Destination $backup
    Write-Host "Backed up existing config to $backup"
}
if ($null -eq $config) {
    $config = [pscustomobject]@{}
}

if (-not $config.providers) {
    $config | Add-Member -NotePropertyName providers -NotePropertyValue ([pscustomobject]@{})
}
$config.providers | Add-Member -NotePropertyName wepocket -NotePropertyValue $template.providers.wepocket -Force
$config | Add-Member -NotePropertyName model -NotePropertyValue $template.model -Force
$config | Add-Member -NotePropertyName compaction -NotePropertyValue $template.compaction -Force

if ($config.PSObject.Properties.Name -contains "comment") {
    $config.PSObject.Properties.Remove("comment")
}

$config | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $ConfigPath
Write-Host "OpenCode config written to $ConfigPath"
Write-Host "Base URL: $BaseURL"
Write-Host 'Select the model with: opencode run --model wepocket/wepocketmodel-2b "your prompt"'
