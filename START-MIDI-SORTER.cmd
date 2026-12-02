@echo off
setlocal
title MIDI-Sorter + ML-Backend
cd /d "%~dp0"

echo ==================================================
echo   MIDI-Sorter + Auftakt-AI ML-Backend starten
echo ==================================================
echo.

echo [1/2] Starte Python ML-Backend (MIDI-Sorter_env auf Port 8765)...
start "MIDI-Sorter ML-Backend (Port 8765)" cmd /k "call Z:\Coding\miniconda3\Scripts\activate.bat && call conda activate MIDI-Sorter_env && cd /d %~dp0 && uvicorn ml.server:app --host 127.0.0.1 --port 8765"

echo [2/2] Starte MIDI-Sorter Frontend (Vite auf Port 3000)...
echo Oeffne gleich im Browser: http://localhost:3000
echo.
npm run dev

endlocal
