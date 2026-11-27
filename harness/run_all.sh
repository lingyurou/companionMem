#!/usr/bin/env bash
# 一条命令跑完：端点体检 → 冒烟 → dev 五配置全量 → 分桶打分。
#
# 前置：lmdeploy 已在本机 8000 端口启动（bash serve_lmdeploy.sh）。
# 用法：
#   bash run_all.sh                 # 默认 dev / c0,c1,c2,c5,c7 / workers=4
#   DATA=test.jsonl bash run_all.sh # 换划分
set -euo pipefail
cd "$(dirname "$0")"

DATA=${DATA:-dev.jsonl}
MODEL_TAG=${MODEL_TAG:-qwen25_32b_awq}
CONFIGS=${CONFIGS:-c0,c1,c2,c5,c7}
WORKERS=${WORKERS:-4}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
PY=${PY:-python3}
OUTDIR=${OUTDIR:-../runs}

mkdir -p "$OUTDIR"
tag=$(basename "$DATA" .jsonl)

echo "=== 1/4 端点体检 ==="
$PY check_endpoint.py --base-url "$BASE_URL" --data "../v0.2/$DATA"

echo "=== 2/4 冒烟（每配置 1 条）==="
$PY run_baselines.py --backend openai --base-url "$BASE_URL" --model auto \
  --data "../v0.2/$DATA" --configs "$CONFIGS" --limit 5 --workers 1 \
  --out "$OUTDIR/smoke_${tag}.jsonl"

echo "=== 3/4 全量 ==="
$PY run_baselines.py --backend openai --base-url "$BASE_URL" --model auto \
  --data "../v0.2/$DATA" --configs "$CONFIGS" --workers "$WORKERS" \
  --out "$OUTDIR/${tag}_$MODEL_TAG.jsonl"

echo "=== 4/4 打分 ==="
$PY score_predictions.py --runs "$OUTDIR/${tag}_$MODEL_TAG.jsonl" \
  --json-out "$OUTDIR/${tag}_$MODEL_TAG.score.json"
