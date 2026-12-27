#!/usr/bin/env bash
# 任意一张卡连续空闲满 30 秒后自动开始；加 --now 则立即在当前空闲的卡上开始。
set -euo pipefail
cd "$(dirname "$0")/../.."
D=experiments/common9-fill
test -x .venv/bin/python
test -f $D/manifest.json
mkdir -p $D/logs $D/runtime
PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 nohup .venv/bin/python -B \
  $D/src/launcher.py "$@" >> $D/logs/waiter.log 2>&1 < /dev/null &
echo "等待程序已启动，PID=$!"
echo "检查：tail -n 5 $D/logs/waiter.log"
