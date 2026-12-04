@echo off
cd /d "%~dp0"

if not exist venv\Scripts\activate.bat goto failed

call venv\Scripts\activate.bat

echo Python environment activated.
echo You are now ready to begin the workshop.

cmd /k
exit /b 0

:failed
echo Virtual environment not found.
echo Please run the setup script first.
pause
exit /b 1
