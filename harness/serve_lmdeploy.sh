#!/usr/bin/env bash
# 启动 lmdeploy OpenAI 兼容端点，供 run_baselines.py --backend openai 使用。
#
# 为什么不用 ollama：ollama 默认把 num_ctx 压到 2048，c7 全量拼接（20 段会话 ~7k token）
# 会被静默截断，实验直接失真；lmdeploy/TurboMind 的 session-len 是硬配置，不会偷偷截断。
#
# 用法（必须在你自己的登录 shell 里跑，沙箱内看不到 GPU）：
#   bash data/companionmem/harness/serve_lmdeploy.sh
#   # 后台常驻：
#   nohup bash data/companionmem/harness/serve_lmdeploy.sh > ~/lmdeploy_cm.log 2>&1 &
#
# 显存前提：V100 32GB × 2，tp=2 时每卡权重约 9.7GB。
# 若 ollama 仍占着显存（nvidia-smi 显示 13.4GB/卡 而 ollama ps 为空 = 僵尸占用），
# 先 sudo systemctl restart ollama 或 pkill -f "ollama serve" 再启本服务。
set -euo pipefail

MODEL=${MODEL:-/home/dx521a/models/Qwen2.5-32B-Instruct-AWQ}
NAME=${NAME:-qwen2.5-32b-awq}
PORT=${PORT:-8000}
TP=${TP:-2}
SESSION_LEN=${SESSION_LEN:-12288}   # c7 上下文 ~7k token，留 1.7x 余量
CACHE=${CACHE:-0.35}                # 与 ollama 共存时压到 0.35，独占可放到 0.6

BIN=/home/dx521a/桌面/lmdeploy_env/bin/lmdeploy
[ -x "$BIN" ] || { echo "找不到 lmdeploy: $BIN" >&2; exit 1; }

echo "[serve] model=$MODEL  tp=$TP  port=$PORT  session_len=$SESSION_LEN  cache=$CACHE"
exec "$BIN" serve api_server "$MODEL" \
  --model-name "$NAME" \
  --server-name 127.0.0.1 \
  --server-port "$PORT" \
  --tp "$TP" \
  --session-len "$SESSION_LEN" \
  --cache-max-entry-count "$CACHE" \
  --log-level INFO
