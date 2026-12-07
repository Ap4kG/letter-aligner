@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo ============================================
echo  Letter Aligner - установка
echo ============================================
echo.

set "UV="
where uv >nul 2>nul && set "UV=uv"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV=%USERPROFILE%\.cargo\bin\uv.exe"

if not defined UV (
    echo uv не найден. Ставлю...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
)
if not defined UV (
    echo.
    echo Не удалось установить uv автоматически.
    echo Поставьте вручную: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)

echo Использую: %UV%
echo.
echo Ставлю зависимости. Первый раз это может занять несколько минут...
"%UV%" sync
if errorlevel 1 (
    echo.
    echo Ошибка установки зависимостей.
    pause
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo.
    echo ffmpeg не найден, пробую поставить через winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo.
        echo Поставьте ffmpeg вручную:
        echo   winget install --id Gyan.FFmpeg -e
        echo или скачайте: https://www.gyan.dev/ffmpeg/builds/
    ) else (
        echo ffmpeg установлен.
    )
)

echo.
echo Готово. Закройте это окно и запустите start-server.cmd
pause
