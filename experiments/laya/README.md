# Laya 本地路由实验

验证本地部署的 [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) 能否作为 Supervisor 首轮路由的快速路径，并在置信度不足时回退 LLM。

## 模型

| 项 | 值 |
|---|---|
| 模型 | `convaiinnovations/laya-multilingual`（mmBERT-base，约 3.2 亿参数） |
| 许可证 | Apache 2.0 |
| 权重体积 | 约 647MB |
| 推理方式 | 纯本地推理，不调用外部 API |

权重不进入仓库（`.gitignore` 已排除 `models/`），按下面步骤下载到 `models/laya-multilingual`。

## 下载与启用

```bash
pip install "laya==0.5.13" huggingface_hub
python experiments/laya/download_laya.py
```

下载脚本通过 `hf-mirror.com` 拉取，并用 `local_dir` 绕过 Windows 符号链接权限问题（WinError 1314）。

`.env` 配置：

```bash
ROUTER_BACKEND=laya
LAYA_MODEL_PATH=models/laya-multilingual
LAYA_CONFIDENCE_THRESHOLD=0.7
```

运行行为：

- 只在首轮路由尝试 Laya，后续 worker 调度与终止逻辑不变
- 先走 coder/chat 确定性规则，再走模型；规则与模型置信度 ≥ 0.7 才采纳
- 模型缺失、加载失败、推理异常或置信度不足时自动回退原 LLM 路由
- 默认 `ROUTER_BACKEND=llm`，不配置时不改变原有行为

## 数据集

| 文件 | 规模 | 说明 |
|---|---|---|
| `routing_eval_120.json` | 120 | 模板题，5 类 × 24 |
| `routing_paraphrase_100.json` | 100 | LLM 改写题，5 类 × 20 |
| `routing_holdout_60.json` | 60 | 留出改写题，5 类 × 12，来自未参与调参的模板 |

## 结果

当前 `app/laya_router.py` 使用的紧凑 criteria（v4）：

| 数据集 | Laya 零样本 | + 规则后处理 | LLM 基线 |
|---|---|---|---|
| 模板 120 | 81.7% | 91.7% | 95.8% |
| 改写 100 | 74.0% | 91.0% | 91.0% |
| 留出 60 | 78.3% | 80.0% | 91.7% |

留出集门控（LLM 基线 91.7% 作为回退）：

| 阈值 | 覆盖率 | 接受样本准确率 | 混合准确率 |
|---|---|---|---|
| 0.5 | 26.7% | 100% | 93.4% |
| 0.7 | 15.0% | 100% | 92.35% |

结论：

- 模板集明显高估真实效果，改写集与留出集更接近线上分布
- 规则层在模板/改写集提升很大，但留出集只有 +1.7pp，存在过拟合，保留作为消融证据
- Laya 的定位是高置信快速路径，不替代 LLM；0.7 阈值下约 15% 请求可跳过 LLM，且接受样本全部正确

早期 compact criteria（v3）结果为模板 78.3%、legacy 25 题 76%、改写 69%，保留在 `laya_eval_v3_results.json` 作为版本对比。

## 复现

```bash
# Laya 零样本（v4 criteria）
python experiments/laya/laya_eval_v4.py

# 留出集：零样本 + 规则后处理 + 门控
python experiments/laya/laya_eval_holdout.py

# 规则层增益
python experiments/laya/rule_boost.py

# 改写集
python experiments/laya/laya_eval_paraphrase.py

# LLM 基线
python experiments/laya/llm_eval_v2.py
python experiments/laya/llm_eval_paraphrase.py
python experiments/laya/llm_eval_holdout.py
```

`laya_eval_v4.py` 依赖 `laya_eval_v3.py` 与 `laya_eval_v2.py`；`laya_eval_holdout.py` 额外依赖 `rule_boost.py`，同目录已全部包含。LLM 基线脚本使用 `OPENROUTER_API_KEY`（从 `.env` 读取）。

## 结果文件

| 文件 | 内容 |
|---|---|
| `laya_eval_v2_results.json` | 长 criteria 基线（含 120/25 题） |
| `laya_eval_v3_results.json` | compact criteria 256/512 token 对比 |
| `laya_eval_v4_results.json` | 当前生产 criteria（零样本/少样本） |
| `laya_eval_paraphrase_results.json` | 改写 100 题 |
| `laya_eval_holdout_results.json` | 留出 60 题，零样本与规则后处理、门控 |
| `rule_boost_results.json` | 规则层在 120/100/25 题上的增益 |
| `llm_eval_*_results.json` | LLM 路由基线 |
