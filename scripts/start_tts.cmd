@echo off
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  echo Run setup_tts.cmd first.
  pause
  exit /b 1
)
echo Open http://127.0.0.1:8765 in your browser. Ctrl+C stops the server.
".venv\Scripts\python.exe" -m voicerag.tts serve --host 127.0.0.1 --port 8765
pause
