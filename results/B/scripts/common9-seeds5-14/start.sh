#!/usr/bin/env bash
# 默认等两张卡都空闲满 60 秒后自动开始；加 --now 则检查空闲后立即开始。
set -euo pipefail
cd "$(dirname "$0")/../.."
D=experiments/common9-seeds5-14
test -x .venv/bin/python
test -f $D/manifest.json
mkdir -p $D/logs $D/runtime
PYTHONPATH= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 nohup .venv/bin/python -B \
  $D/src/launcher.py "$@" >> $D/logs/waiter.log 2>&1 < /dev/null &
echo "等待程序已启动，PID=$!"
echo "检查：tail -n 5 $D/logs/waiter.log"
