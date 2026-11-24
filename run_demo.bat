@echo off
cd /d %~dp0
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe app\demo.py
) else (
    python app\demo.py
)
