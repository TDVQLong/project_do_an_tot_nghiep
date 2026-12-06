@echo off
chcp 65001 > nul
title Interactive Document AI - Graduation Thesis

cd /d "%~dp0.."

echo =====================================================================
echo  INTERACTIVE DOCUMENT AI - TRICH XUAT BIEU DO & HINH ANH TRONG VAN BAN
echo  Do an tot nghiep: Tran Dang Vuong Quoc Long - KHMT K22A
echo =====================================================================
echo.

if not exist ".env" (
    echo [!] Chua tim thay file .env! Hay sao chep .env.example thanh .env va dien OPENROUTER_API_KEY.
    pause
    exit /b 1
)

set "PYTHON_BIN=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python39-32\python.exe" (
    set "PYTHON_BIN=%LOCALAPPDATA%\Programs\Python\Python39-32\python.exe"
)

echo [*] Dang khoi dong server tai http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
"%PYTHON_BIN%" -m app.main

pause
