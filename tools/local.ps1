# Run the CPU environment prepared alongside this checkout, without Drive.
$ErrorActionPreference = 'Stop'
$workspace = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$venv = Join-Path $workspace '.check/ifcap-env'
$python = Join-Path $venv 'Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) {
    throw "Missing local Python environment at $venv"
}
$overrides = @{
    IFCAP_HOME = Join-Path $workspace '.check/ifcap'
    IFCAP_ARCHIVES = Join-Path $workspace 'data/ifcap-release-v1.0'
    IFCAP_MODELS = Join-Path $workspace 'data/ifcap-models'
    IFCAP_LOCAL_ONLY = '1'
    IFCAP_DEVICE = 'cpu'
    OMP_NUM_THREADS = '3'
    PYTHONUTF8 = '1'
    PATH = (Join-Path $venv 'Lib/site-packages/jdk4py/java-runtime/bin') + ';' + $env:PATH
}
$original = @{}
try {
    foreach ($key in $overrides.Keys) {
        $original[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $overrides[$key])
    }
    & $python -u (Join-Path $PSScriptRoot 'molab.py') @args
    if ($LASTEXITCODE) { throw "IFCap exited with code $LASTEXITCODE" }
} finally {
    foreach ($key in $original.Keys) {
        [Environment]::SetEnvironmentVariable($key, $original[$key])
    }
}
