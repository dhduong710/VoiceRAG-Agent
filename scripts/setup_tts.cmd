@echo off
setlocal
cd /d "%~dp0.."
set PYTHONUTF8=1
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements-tts.lock.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --no-deps -e .
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m voicerag.tts download-voice
if errorlevel 1 goto failed
echo Setup complete. Run start_tts.cmd and open http://127.0.0.1:8765
pause
exit /b 0
:failed
echo Setup failed. Read the error above before retrying.
pause
exit /b 1
