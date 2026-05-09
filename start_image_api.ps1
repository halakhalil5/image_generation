$ErrorActionPreference = 'Stop'

$projectPath = 'C:\Users\Dell\OneDrive\Desktop\image_generation\image_generation'
$pythonPath = 'E:\venvs\image_generation\Scripts\python.exe'
$scriptPath = Join-Path $projectPath 'from diffusers import StableDiffusionPip.py'

Set-Location $projectPath

# Low-memory settings for stability on this machine.
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

# Keep large caches and temp files on E: drive.
$env:HF_HOME = 'E:\hf_cache'
$env:TRANSFORMERS_CACHE = 'E:\hf_cache\transformers'
$env:TORCH_HOME = 'E:\hf_cache\torch'
$env:PIP_CACHE_DIR = 'E:\hf_cache\pip'
$env:TEMP = 'E:\temp'
$env:TMP = 'E:\temp'

if (-not $env:HF_TOKEN) {
	$userToken = [Environment]::GetEnvironmentVariable('HF_TOKEN', 'User')
	if ($userToken) {
		$env:HF_TOKEN = $userToken
	}
}

if ($env:HF_TOKEN) {
	$env:HUGGING_FACE_HUB_TOKEN = $env:HF_TOKEN
	Write-Host 'Using Hugging Face token from environment.'
} else {
	Write-Host 'No Hugging Face token found in the environment.'
}

Write-Host 'Starting image API...'
Write-Host 'Health URL: http://127.0.0.1:8000/health'
Write-Host ''

& $pythonPath $scriptPath
