@echo off
setlocal
cd /d "%~dp0.."
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
where py >nul 2>nul
if errorlevel 1 goto try_python
py -3 "%~dp0batch_and_shutdown.py" --watch-only %*
goto done
:try_python
where python >nul 2>nul
if errorlevel 1 (
  echo [SubtitleDock] Python 3 is required on the host for the shutdown watcher.
  exit /b 1
)
python "%~dp0batch_and_shutdown.py" --watch-only %*
:done
exit /b %ERRORLEVEL%
