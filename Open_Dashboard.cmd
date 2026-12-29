@echo off
setlocal
title Crowd Safety Dashboard
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
    echo Install Python, enable its PATH option, and open this launcher again.
    pause
    exit /b 1
)
python -c "import importlib.util as u; from importlib.metadata import version; assert version('gradio').split('.')[0] == '6'; assert version('ultralytics') == '8.4.178'; assert all(u.find_spec(m) for m in ('PIL','numpy','torch','torchvision'))" >nul 2>&1
if errorlevel 1 (
    echo Installing the missing dashboard dependencies.
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Setup could not finish. See the package installation error above.
        pause
        exit /b 1
    )
)
python -X faulthandler app.py %*
set "DASHBOARD_EXIT=%ERRORLEVEL%"
if not "%DASHBOARD_EXIT%"=="0" (
    echo.
    echo The dashboard stopped with exit code %DASHBOARD_EXIT%.
    pause
)
exit /b %DASHBOARD_EXIT%
