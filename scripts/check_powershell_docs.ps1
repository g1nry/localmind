$ErrorActionPreference = 'Stop'
$GuidePath = Join-Path $PSScriptRoot '..\docs\windows.md'
$GuideText = [System.IO.File]::ReadAllText($GuidePath, [System.Text.Encoding]::UTF8)
$Blocks = [regex]::Matches($GuideText, '(?ms)^```powershell\r?\n(.*?)^```[ \t]*\r?$')
if ($Blocks.Count -eq 0) { throw 'No PowerShell examples found.' }
$BlockIndex = 0
foreach ($Block in $Blocks) {
    $BlockIndex++
    $Tokens = $null
    $ParseErrors = $null
    $null = [System.Management.Automation.Language.Parser]::ParseInput(
        $Block.Groups[1].Value, [ref]$Tokens, [ref]$ParseErrors
    )
    if ($ParseErrors.Count -gt 0) {
        throw "PowerShell example ${BlockIndex}: $($ParseErrors | Out-String)"
    }
}
Write-Output "Parsed $($Blocks.Count) PowerShell examples; no commands were executed."
