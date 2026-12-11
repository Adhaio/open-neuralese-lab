@echo off
title Open Neuralese Engine (ONP-v1)
cd /d "%~dp0"
echo ========================================================
echo   OPEN NEURALESE ENGINE - Iniciando nucleo latente...
echo   (Auto-adaptacion GPU / RAM activada)
echo ========================================================
start "" "http://127.0.0.1:8010"
.\.venv\Scripts\python.exe app_neuralese.py
pause
