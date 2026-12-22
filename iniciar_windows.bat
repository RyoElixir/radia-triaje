@echo off
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || (echo Instala Python 3.11 o superior desde python.org & pause & exit /b 1)
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Fallo la instalacion & rmdir /s /q .venv & pause & exit /b 1)
)
.venv\Scripts\python -m streamlit run app.py
pause
