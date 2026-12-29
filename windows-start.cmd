@echo off
cd /d "%~dp0"
uv run --no-dev -m drum_transcriber %*
pause
