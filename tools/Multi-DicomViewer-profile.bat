@echo off
rem Multi-DicomViewer - load-time measurement mode (MDV_PROFILE=1).
rem Drop the .territory.json once, wait for the VR, then close the app.
rem The report (step names + seconds only, no patient data) is written to
rem %USERPROFILE%\.multi-dicomviewer\logs\territory_profile_*.txt
rem and that folder opens when the app is closed.
cd /d "%~dp0.."
set MDV_PROFILE=1
echo [MDV_PROFILE=1] Drop the .territory.json, wait for the VR, then close the app.
where py >nul 2>nul
if errorlevel 1 (python run.py) else (py run.py)
if exist "%USERPROFILE%\.multi-dicomviewer\logs" start "" explorer "%USERPROFILE%\.multi-dicomviewer\logs"
