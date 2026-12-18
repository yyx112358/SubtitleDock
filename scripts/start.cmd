@echo off
setlocal
cd /d "%~dp0.."
if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "PATH=%ProgramFiles%\Docker\Docker\resources\bin;%PATH%"

set "MODE="
set "INBOX_PATH="
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--inbox" (
  if "%~2"=="" goto usage
  set "MODE=%~2"
  shift
  shift
  goto parse_args
)
if /i "%~1"=="--inbox-path" (
  if "%~2"=="" goto usage
  set "INBOX_PATH=%~2"
  shift
  shift
  goto parse_args
)
goto usage

:usage
echo [SubtitleDock] Usage: scripts\start.cmd [--inbox auto^|local^|nas] [--inbox-path D:/Videos]
exit /b 1

:args_done
if not defined MODE goto mode_done
if /i "%MODE%"=="auto" set "INBOX_MODE=auto"
if /i "%MODE%"=="local" set "INBOX_MODE=local"
if /i "%MODE%"=="nas" set "INBOX_MODE=nas"
if not defined INBOX_MODE (
  echo [SubtitleDock] --inbox must be auto, local or nas.
  exit /b 1
)
:mode_done
if defined INBOX_PATH set "INBOX_HOST_PATH=%INBOX_PATH:/=/%"

where docker >nul 2>nul
if errorlevel 1 (
  echo [SubtitleDock] Docker was not found in PATH. Install Docker Desktop first.
  exit /b 1
)
docker compose version >nul 2>nul
if errorlevel 1 (
  echo [SubtitleDock] docker compose is not available. Update Docker Desktop.
  exit /b 1
)
docker info >nul 2>nul
if errorlevel 1 (
  echo [SubtitleDock] Docker daemon is not running. Start Docker Desktop and wait until it is ready.
  exit /b 1
)

if not exist ".env" (
  copy /y ".env.example" ".env" >nul
  echo [SubtitleDock] Created .env from .env.example.
  echo [SubtitleDock] Edit .env and set LLM_API_KEY, then run start.cmd again.
  exit /b 1
)
findstr /R /C:"^LLM_API_KEY=." ".env" >nul
if errorlevel 1 (
  echo [SubtitleDock] WARNING: LLM_API_KEY is empty in .env. Translation will fail unless you
  echo          use a local OpenAI-compatible service or set target=source.
)
if not exist "inbox" mkdir "inbox"
if not exist "data" mkdir "data"
if not exist "models" mkdir "models"

if defined INBOX_MODE echo [SubtitleDock] INBOX_MODE=%INBOX_MODE%
if defined INBOX_PATH echo [SubtitleDock] INBOX_HOST_PATH=%INBOX_HOST_PATH%
docker compose up -d --build
if errorlevel 1 exit /b 1
echo.
echo [SubtitleDock] Started: http://127.0.0.1:18000
echo Logs: scripts\logs.cmd    Stop: scripts\stop.cmd    Check: scripts\doctor.cmd
endlocal
