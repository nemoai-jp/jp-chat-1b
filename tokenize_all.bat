@echo off
chcp 65001 >nul
cd /d C:\Users\mashi\Desktop\jp-chat-1b
set THREADS=20
set TOKENIZE_THREADS=%THREADS%
set PYTHONIOENCODING=utf-8

start "tokenize-monitor" tools\venv\Scripts\python.exe scripts\tokenize_monitor.py
timeout /t 3 >nul
start "" http://127.0.0.1:8352/

echo Starting tokenization on jobboard with CPU THREADS=%THREADS%. Log: data\tokenize_run.log
python C:\Users\mashi\Desktop\jobboard\jobboard.py run --cpu %THREADS% --pausable --est 60 --name "jp-chat-1b full tokenization (fast: llama.dll in-process, text fix + minor check)" --owner jp-chat-1b --log data\tokenize_run.log -- tools\venv\Scripts\python.exe scripts\tokenize_corpus.py
echo.
echo Done. Check the end of data\tokenize_run.log for results.
pause