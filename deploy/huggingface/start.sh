#!/bin/bash
# Starts the online demo: FastAPI + Streamlit behind nginx on port 7860.
set -e
cd "$(dirname "$0")/../.."          # repository root
export XRAY_AUTH="${XRAY_AUTH:-1}"  # accounts ON in the online demo

python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --root-path /api &
python -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501 \
    --server.headless true --server.enableXsrfProtection false --server.enableCORS false \
    --browser.gatherUsageStats false &
exec nginx -c "$(pwd)/deploy/huggingface/nginx.conf" -g "daemon off;"
