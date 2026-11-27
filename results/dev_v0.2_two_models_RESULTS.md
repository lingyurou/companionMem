# CompanionMem v0.2 双划分 × 双模型五配置结果（Qwen2.5-32B-AWQ / deepseek-v4-flash）

- 时间：2026-11-26 深夜 ~ 11-27 凌晨
- 后端 A：lmdeploy 0.10.2，Qwen2.5-32B-Instruct-AWQ，tp=2（2×V100），session-len 12288，端口 8000
- 后端 B：kelu 中转 OpenAI 兼容端点（key 走环境变量，不落盘），模型 `deepseek-v4-flash`（混合推理）
- 数据：v0.2 dev / test 各 4 段对话 × 12 探针 × 5 配置 = 240 次推理 / 模型 / 划分，共 960 次
- 文件：`{dev,test}_{qwen25_32b_awq,deepseek_v4_flash}{.jsonl,.score.json}`

## 主表（answerable 准确率，n=40/格）

| 配置 | Qwen dev | Qwen test | DS-v4 dev | DS-v4 test |
| --- | --- | --- | --- | --- |
| c0 无上下文 | 5.0 | 12.5 | 0.0 | 0.0 |
| c1 近因窗口 | 0.0 | 0.0 | 0.0 | 0.0 |
| c2 BM25 top-3 | 62.5 | 52.5 | 60.0 | 55.0 |
| c5 神谕记忆 | 85.0 | 85.0 | 85.0 | 77.5 |
| c7 全量上下文 | 72.5 | 67.5 | **90.0** | **95.0** |
| 弃答题（8 题） | 100 | 100 | 100 | 100 |

检索缺口 c5 − c2（同模型同划分配对）：Qwen +22.5 / +32.5；DS +25.0 / +22.5 → **稳定 22~32pp，四个格子全部成立**。

## 核心结论（跨模型、跨划分均成立）

1. **瓶颈在检索，且换更强的模型修不好。** c2 在两个模型、两个划分上全部落在 52~62%；
   c5 给对行就到 78~85%。检索缺口 22~32pp 是本基准最稳定的量。
2. **强模型大幅缩小"全量上下文 vs 精准记忆"的差距，甚至反超。** Qwen-32B 上 c7 比 c5
   低 5~17.5pp；DS-v4 上 c7 反超 c5 12.5~17.5pp（test 上 95.0，temporal 75%）。
   说明"该用检索还是该塞全文"的答案随模型能力移动——但 c1（近因窗口）在所有格子都是 0，
   说明"窗口内没有的信息"无论多强的模型都拿不到。
3. **时间推理是普遍最弱轴。** 除 DS-v4 test 的 c7（75%）外，所有格子的 temporal 都在
   0~75% 之间震荡，小样本（n=8）下波动大，v0.3 需要扩到 3 倍样本。
4. **弃答行为分层清晰。** c0 无上下文：DS 全弃答（0%），Qwen 偶尔猜（5~12.5%，且 v0.1
   观察到会稳定编造同一个错值）；c1 拿着不相关的窗口：两模型都几乎全弃答。
   "会弃答"与"有事实约束"仍是两件事，c2 的 over_abs（12~18/40）说明检索给错行时
   模型倾向于说"不知道"而不是拿别处的行硬凑——这对陪伴场景是安全的好性质。

## 工程备注

- kelu 端点偶发 HTTP 500 打断过一轮（80/240 处）；`OpenAIBackend._post` 已加指数退避重试
  （429/5xx 重试 4 次），重跑全程无中断。
- DS-v4-flash 小 max_tokens 会被 reasoning 吃光 → content=None；后端已兜底回退 reasoning
  字段，实验统一 max_tokens=512。
- 打分规则修复（c5 引用前缀需在 norm() 之前剥）后用 `--rescore` 重算，无需重跑推理。
- 复现：`bash harness/run_all.sh`（本地 lmdeploy）；kelu 后端
  `OPENAI_API_KEY=... python3 run_baselines.py --backend openai --base-url https://ai.kelu.org/v1
  --model deepseek-v4-flash --data ../v0.2/test.jsonl --configs c0,c1,c2,c5,c7 --workers 4 --max-new-tokens 512 --out ...`
