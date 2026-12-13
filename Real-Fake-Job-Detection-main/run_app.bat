@echo off
setlocal
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
set STREAMLIT_SERVER_SHOW_EMAIL_PROMPT=false

rem 1. Uu tien moi truong .venv da cai du thu vien
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import streamlit, numpy, pandas, scipy, sklearn, joblib" >nul 2>&1
    if not errorlevel 1 goto run_venv
)

rem 2. Neu nguoi dung cau hinh bien moi truong JOBGUARD_PYTHON san thu vien
if defined JOBGUARD_PYTHON (
    "%JOBGUARD_PYTHON%" -c "import streamlit, numpy, pandas, scipy, sklearn, joblib" >nul 2>&1
    if not errorlevel 1 goto run_configured
)

rem 3. Thu tim Python co san de tu dong tao .venv va cai requirements.txt lan dau
set "BASE_PY="
for %%V in (-3.13 -3.12 -3.11 -3) do (
    if not defined BASE_PY (
        py %%V -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
        if not errorlevel 1 set "BASE_PY=py %%V"
    )
)
if not defined BASE_PY (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 set "BASE_PY=python"
)
if not defined BASE_PY (
    python3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>&1
    if not errorlevel 1 set "BASE_PY=python3"
)

if not defined BASE_PY (
    echo.
    echo [JobGuard] Khong tim thay Python 3.9+ tren may tinh nay.
    echo Vui long cai dat Python ^(khuyen nghi Python 3.11 - 3.13^) tu https://www.python.org/downloads/
    echo Luu y: Tich chon "Add python.exe to PATH" khi cai dat, sau do mo lai run_app.bat.
    echo.
    pause
    exit /b 1
)

echo.
echo [JobGuard] Lan chay dau tien - dang thiet lap moi truong tu dong...
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao ^(.venv^)...
    %BASE_PY% -m venv .venv
    if errorlevel 1 (
        echo [Loi] Khong the tao .venv. Vui long kiem tra lai ban cai dat Python.
        pause
        exit /b 1
    )
)

echo [2/3] Dang cai dat thu vien tu requirements.txt ^(co the mat 1-3 phut tuy mang^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [Loi] Cai dat thu vien khong thanh cong. Vui long kiem tra ket noi Internet va thu lai.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import streamlit, numpy, pandas, scipy, sklearn, joblib" >nul 2>&1
if errorlevel 1 (
    echo [Loi] Thieu thu vien sau khi cai dat. Vui long kiem tra requirements.txt.
    pause
    exit /b 1
)

:run_venv
echo [3/3] Dang khoi dong JobGuard... Trinh duyet se tu dong mo tai http://127.0.0.1:8501
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 pause
exit /b

:run_configured
echo Dang khoi dong JobGuard... Trinh duyet se tu dong mo tai http://127.0.0.1:8501
"%JOBGUARD_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 pause
exit /b
