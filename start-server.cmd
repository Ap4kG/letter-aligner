@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Сначала запустите install.cmd
    pause
    exit /b 1
)
if not exist "checkpoints\gpu_base.pt" (
    echo Не найден файл модели: checkpoints\gpu_base.pt
    pause
    exit /b 1
)

set "LETTER_MODEL=checkpoints\gpu_base.pt"
start "" /min cmd /c "timeout /t 3 >nul & start http://127.0.0.1:8765"
".venv\Scripts\python.exe" -m letter_aligner serve --port 8765
pause
