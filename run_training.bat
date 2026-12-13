@echo off
cd /d "%~dp0"
echo === ESP Chat LM training ===
where py >nul 2>nul || (echo Python not found. Install Python 3.11+ from python.org and re-run. & pause & exit /b 1)
py -3 -m pip install --upgrade pip
py -3 -c "import torch" 2>nul || py -3 -m pip install torch --index-url https://download.pytorch.org/whl/cu128
py -3 -m pip install numpy
py -3 train_esp_chat.py %*
echo.
echo Finished. Output: esp_chat_14m.espl
pause
