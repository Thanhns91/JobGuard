#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/Real-Fake-Job-Detection-main"
exec bash ./run_app.sh
