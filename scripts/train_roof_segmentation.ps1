param(
    [Parameter(Mandatory = $true)]
    [string]$RunId,

    [string[]]$ExperimentNames,

    [int]$Epochs = 50,

    [int]$ImageSize = 256,

    [switch]$Overwrite
)

$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = 'C:\Users\user\anaconda3\envs\lod2_vlm\python.exe'
$ConfigPath = Join-Path $ProjectRoot 'config\config.yaml'

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found for env 'lod2_vlm': $PythonExe"
}

if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "Config file not found: $ConfigPath"
}

$Args = @(
    '-u',
    '-m', 'src.cli',
    'train-roof-segmentation',
    '--config', $ConfigPath,
    '--run-id', $RunId,
    '--image-size', $ImageSize
)

if ($ExperimentNames -and $ExperimentNames.Count -gt 0) {
    $Args += '--experiment-names'
    $Args += $ExperimentNames
}

if ($PSBoundParameters.ContainsKey('Epochs')) {
    $Args += '--epochs'
    $Args += [string]$Epochs
}

if ($Overwrite) {
    $Args += '--overwrite'
}

Push-Location $ProjectRoot
try {
    $env:PYTHONUNBUFFERED = '1'
    & $PythonExe @Args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
