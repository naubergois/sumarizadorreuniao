#!/bin/sh
# Sobe o app de triagem e mantém na porta 8510 (ajuste se precisar).
cd "$(dirname "$0")"
exec ./.venv/bin/streamlit run app_diagnostico.py \
  --server.headless true \
  --server.port 8510 \
  --browser.gatherUsageStats false
