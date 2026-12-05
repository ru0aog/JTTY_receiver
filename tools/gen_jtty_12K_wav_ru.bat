@echo off  
chcp 65001 >nul  
setlocal  
  
set SCRIPT=tools\gen_jtty_12K_wav_ru.py  
set NAME=JttyWavGenerator  
  
python --version >nul 2>&1  
if errorlevel 1 (  
    echo [ОШИБКА] Python не найден в PATH  
    exit /b 1  
)  
  
python -m PyInstaller --version >nul 2>&1  
if errorlevel 1 (  
    echo Установка PyInstaller...  
    python -m pip install --upgrade pyinstaller  
    if errorlevel 1 exit /b 1  
)  
  
python -c "import numpy" >nul 2>&1  
if errorlevel 1 python -m pip install numpy  
  
python -m PyInstaller --noconfirm --clean --onefile --windowed --name %NAME% %SCRIPT%  
if errorlevel 1 (  
    echo [ОШИБКА] Сборка не удалась  
    exit /b 1  
)  
  
echo.  
echo Готово: dist\%NAME%.exe  
endlocal  