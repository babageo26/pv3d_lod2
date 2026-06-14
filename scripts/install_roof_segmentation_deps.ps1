param()

$ErrorActionPreference = 'Stop'

$PythonExe = 'C:\Users\user\anaconda3\envs\lod2_vlm\python.exe'

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found for env 'lod2_vlm': $PythonExe"
}

& $PythonExe -m pip install transformers safetensors
