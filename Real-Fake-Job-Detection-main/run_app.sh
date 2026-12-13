#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_SHOW_EMAIL_PROMPT=false

if [ -x ".venv/bin/python" ] && .venv/bin/python -c "import streamlit, numpy, pandas, scipy, sklearn, joblib" >/dev/null 2>&1; then
    exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false
fi

BASE_PY=""
for cmd in python3 python; do
    if command -v "$cmd" >/dev/null 2>&1 && "$cmd" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)" >/dev/null 2>&1; then
        BASE_PY="$cmd"
        break
    fi
done

if [ -z "$BASE_PY" ]; then
    echo "[JobGuard] Khong tim thay Python 3.9+ tren may. Vui long cai Python 3.11 - 3.13 roi chay lai."
    exit 1
fi

echo "[JobGuard] Lan chay dau tien - dang thiet lap moi truong..."
if [ ! -x ".venv/bin/python" ]; then
    echo "[1/3] Dang tao .venv..."
    "$BASE_PY" -m venv .venv
fi

echo "[2/3] Dang cai dat thu vien tu requirements.txt..."
.venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Dang khoi dong JobGuard tai http://127.0.0.1:8501..."
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.headless false --server.showEmailPrompt false --browser.gatherUsageStats false
