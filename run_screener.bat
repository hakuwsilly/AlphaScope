@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================
echo  ??AI???????? - ????
echo =========================================
echo.
python main.py --export --top 20
echo.
pause
