@echo off
cd /d "%~dp0"
echo Launching Article Summarization Streamlit App...
python -m streamlit run app.py
pause
