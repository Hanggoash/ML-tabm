#!/usr/bin/env bash
set -euo pipefail
cd /path/to/TabM
test -x .venv/bin/python
test -f experiments/common9-v1/manifest.json
mkdir -p experiments/common9-v1/logs experiments/common9-v1/runtime
PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 nohup .venv/bin/python -B \
  experiments/common9-v1/src/launcher.py "$@" \
  >> experiments/common9-v1/logs/waiter.log 2>&1 < /dev/null &
echo "启动程序已提交，PID=$!；--now为立即检查启动，默认等待双卡空闲60秒。"
echo "检查：tail -n 20 experiments/common9-v1/logs/waiter.log"
