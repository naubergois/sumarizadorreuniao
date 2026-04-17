#!/bin/sh
cd "$(dirname "$0")"
exec ./.venv/bin/streamlit run app_imagem_exame.py \
  --server.headless true \
  --server.port 8512 \
  --browser.gatherUsageStats false
