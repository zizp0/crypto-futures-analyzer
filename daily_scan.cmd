@echo off
rem Ручной запуск ежедневного скана (двойной клик).
rem Планировщик Windows запускает daily_scan.py напрямую (задание
rem "CryptoAnalyzerDailyScan") — этот файл нужен, чтобы прогнать скан вручную.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" "daily_scan.py" 2>nul
if errorlevel 1 (
    echo.
    echo Ошибка — подробности в daily_scan.log
) else (
    echo.
    echo Готово. Подробности в daily_scan.log
)
pause
