# Start the configured local CubeSandbox service, refreshing its WSL address if needed.
param([string]$Distribution = 'Ubuntu-24.04', [string]$Python = 'python')

$ErrorActionPreference = 'Stop'
& wsl.exe -d $Distribution -u root -- bash /root/cubesandbox-setup/start-local.sh
if ($LASTEXITCODE -ne 0) {
    throw "CubeSandbox startup failed with exit code $LASTEXITCODE."
}

# The application owns the file setting; configure only its dedicated host root.
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -m app.sandbox_files_setup --distribution $Distribution
    if ($LASTEXITCODE -ne 0) {
        throw "CubeSandbox file storage setup failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
