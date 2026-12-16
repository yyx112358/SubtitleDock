@echo off
setlocal
cd /d "%~dp0.."
if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "PATH=%ProgramFiles%\Docker\Docker\resources\bin;%PATH%"
if not exist ".env" (
  echo [SubtitleDock] .env not found. Run start.cmd once to create it, then edit LLM_API_KEY.
  exit /b 1
)
docker compose run --rm --no-deps app python -m subtitledock.cli download-models %*
endlocal
