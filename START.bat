@echo off
rem ---------------------------------------------------------------------
rem  Crypto Futures Analyzer - launcher. Just double click this file.
rem  All checks and messages live in tools\launch.ps1, because PowerShell
rem  prints Russian text correctly in any console code page.
rem ---------------------------------------------------------------------
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\launch.ps1" %*

rem 9009 = PowerShell was not found; keep the window open so it can be read
if errorlevel 9009 pause
