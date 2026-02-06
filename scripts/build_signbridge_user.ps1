$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Py = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

& $Py -m pip install --upgrade pyinstaller

& $Py -m PyInstaller --noconfirm --clean --onedir --windowed --name SignBridgeUser `
  --add-data "checkpoints\99_model.pt;checkpoints" `
  "src\signbridge_user_app.py"

Write-Host "Built: dist\SignBridgeUser\SignBridgeUser.exe" -ForegroundColor Green
