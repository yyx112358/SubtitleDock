@echo off
setlocal
cd /d "%~dp0.."
if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" set "PATH=%ProgramFiles%\Docker\Docker\resources\bin;%PATH%"
docker compose logs -f --tail=200 app
endlocal
