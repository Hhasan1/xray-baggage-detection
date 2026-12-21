@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0
echo X-Ray Bagaj Nesne Tespit Arayuzu baslatiliyor...
echo Tarayicida otomatik acilmazsa: http://localhost:8501
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless false
pause
