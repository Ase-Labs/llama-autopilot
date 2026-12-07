$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 .\llama_autopilot.py @args
} else {
    & python .\llama_autopilot.py @args
}
