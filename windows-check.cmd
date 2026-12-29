@echo off
rem Drop a song file on this icon to measure time and memory.
cd /d "%~dp0"
uv run --no-dev -m drum_transcriber.measure "%~1"
pause
