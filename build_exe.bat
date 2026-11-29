@echo off  
cd /d "%~dp0"  
  
if "%1"=="deps" (  
    echo === Installing dependencies ===  
    python -m pip install pyinstaller sounddevice soundfile numpy pillow  
    if errorlevel 1 goto :fail  
)  
  
echo === Building exe ===  
python -m PyInstaller --noconfirm --onefile --windowed --name JTTY_receiver --collect-all sounddevice --collect-all soundfile JTTY_receiver.py  
if errorlevel 1 goto :fail  
  
echo.  
echo Done: %~dp0dist\JTTY_receiver.exe  
echo.  
set /p RUN="Run now? [y/N]: "  
if /i "%RUN%"=="y" start "" "%~dp0dist\JTTY_receiver.exe"  
goto :eof  
  
:fail  
echo.  
echo BUILD FAILED  
pause  