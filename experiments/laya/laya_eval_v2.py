"""Plan A: improved Laya routing evaluation with Chinese labels, instructions, and few-shot examples."""

import collections
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "laya-multilingual"
EVAL_120 = BASE_DIR / "routing_eval_120.json"
LEGACY_25 = PROJECT_ROOT / "benchmark_data" / "routing_test_data.json"
OUT = BASE_DIR / "laya_eval_v2_results.json"

ZH_TO_EN = {
    "结构化查询": "sqler",
    "图谱关系检索": "graph_kg",
    "向量文档检索": "vec_kg",
    "闲聊": "chat",
    "代码计算": "coder",
}
EN_LABELS = ["sqler", "graph_kg", "vec_kg", "chat", "coder"]

CRITERIA = {
    "结构化查询": (
        "问具体数值、金额、销量、市场份额、利润率、客户名单、排名或统计汇总；"
        "答案来自结构化数据库。不要选它，如果问题问的是实体关系、技术细节，或要求画图计算。"
    ),
    "图谱关系检索": (
        "问实体之间的关系，如合作伙伴、供应商、竞争对手、子公司、投资、业务地区、供应链关系；"
        "需要多跳关系推理。不要选它，如果问题只要技术描述、数值统计，或要求画图。"
    ),
    "向量文档检索": (
        "问技术细节、产品特点、战略描述、原因、背景、论文方法；"
        "答案在文档段落里。不要选它，如果问题问的是实体关系、数值统计，或要求画图计算。"
    ),
    "闲聊": (
        "问候、感谢、告别、自我介绍、总结对话，或与知识库无关的元问题。"
        "不要选它，如果问题需要查询公司、技术、销售或关系数据。"
    ),
    "代码计算": (
        "明确要求用代码计算、推导、生成图表或统计分析。"
        "不要选它，除非用户明确要求计算、推导或画图。"
    ),
}

POLICY = (
    "你是路由分类器。根据用户问题选择最合适的数据源。\n"
    "路由规则：\n"
    "- 结构化查询：问具体数值、金额、销量、份额、利润率、客户名单、排名、统计汇总。\n"
    "- 图谱关系检索：问实体之间的关系，如合作伙伴、供应商、竞争对手、子公司、投资、业务地区、供应链关系。\n"
    "- 向量文档检索：问技术细节、产品特点、战略描述、原因、背景、论文方法。\n"
    "- 闲聊：问候、感谢、告别、自我介绍、总结对话、与知识库无关的元问题。\n"
    "- 代码计算：明确要求用代码计算、推导、生成图表、统计分析。\n"
    "判断原则：问关系选图谱；问细节选向量；问数字选结构化；问计算或画图选代码；问候闲聊选闲聊。\n"
)

EXAMPLES = (
    "示例：\n"
    "「小米的销售额是多少」→ 结构化查询\n"
    "「小米有哪些合作伙伴」→ 图谱关系检索\n"
    "「小米的快充技术有什么特点」→ 向量文档检索\n"
    "「你好」→ 闲聊\n"
    "「计算小米和华为的营收增长率」→ 代码计算\n"
)


def load_rows(path: Path, source: str):
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = source
    return rows


def evaluate(agent, rows, instructions: str, label: str):
    states = [row["question"] for row in rows]
    questions = {
        "route": {
            "type": "choice",
            "instructions": instructions,
            "criteria": CRITERIA,
        }
    }

    start = time.perf_counter()
    outputs = agent.predict_batch(states, questions, batch_size=8)
    elapsed = time.perf_counter() - start
    if len(outputs) != len(rows):
        raise RuntimeError(f"batch output size mismatch: {len(outputs)} vs {len(rows)}")

    details = []
    for row, out in zip(rows, outputs):
        answer = out["answers"]["route"]
        predicted_zh = answer.get("choice")
        predicted = ZH_TO_EN.get(predicted_zh, predicted_zh)
        confidence = answer.get("confidence")
        if confidence is None:
            probabilities = answer.get("probabilities") or {}
            confidence = max(probabilities.values()) if probabilities else None
        details.append(
            {
                "id": row.get("id"),
                "question": row["question"],
                "expected": row["expected_worker"],
                "predicted": predicted,
                "predicted_zh": predicted_zh,
                "correct": predicted == row["expected_worker"],
                "confidence": confidence,
                "abstain": answer.get("abstain"),
                "route": answer.get("route"),
                "prediction_set": answer.get("prediction_set"),
                "source": row["source"],
            }
        )

    # realistic single-request latency on 5 samples (batch amortized latency is also reported)
    sample = states[:5]
    single_start = time.perf_counter()
    for state in sample:
        agent.predict(state, questions)
    single_ms = (time.perf_counter() - single_start) * 1000 / len(sample)

    total = len(details)
    correct = sum(1 for d in details if d["correct"])
    per_worker = {}
    for d in details:
        stats = per_worker.setdefault(d["expected"], {"total": 0, "correct": 0})
        stats["total"] += 1
        stats["correct"] += int(d["correct"])

    matrix = collections.Counter((d["expected"], d["predicted"]) for d in details)
    return {
        "label": label,
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "batch_ms_per_sample": elapsed * 1000 / total,
        "single_ms": single_ms,
        "abstain_rate": sum(1 for d in details if d["abstain"]) / total,
        "per_worker": per_worker,
        "confusion": {f"{e}->{p}": c for (e, p), c in matrix.items()},
        "details": details,
    }


def print_summary(summary):
    print(
        f"\n[{summary['label']}] accuracy={summary['accuracy']:.1%} "
        f"({summary['correct']}/{summary['total']}) "
        f"batch={summary['batch_ms_per_sample']:.0f}ms/样本 "
        f"single={summary['single_ms']:.0f}ms/请求 "
        f"abstain={summary['abstain_rate']:.1%}"
    )
    for worker, stats in sorted(summary["per_worker"].items()):
        acc = stats["correct"] / stats["total"] if stats["total"] else 0
        print(f"  {worker:<9} {stats['correct']}/{stats['total']} = {acc:.1%}")
    print("  confusion:", summary["confusion"])


def main():
    import laya

    eval_120 = load_rows(EVAL_120, "template_120")
    legacy_25 = load_rows(LEGACY_25, "legacy_25")

    print(f"loading {MODEL_PATH} ...")
    agent = laya.Agent(str(MODEL_PATH))
    agent.predict("小米有哪些合作伙伴", {"route": {"type": "choice", "instructions": POLICY, "criteria": CRITERIA}})

    summaries = []
    for label, instructions in [
        ("zh_base", POLICY),
        ("zh_fewshot", POLICY + EXAMPLES),
    ]:
        summaries.append(evaluate(agent, eval_120, instructions, f"120_{label}"))
        summaries.append(evaluate(agent, legacy_25, instructions, f"25_{label}"))

    for summary in summaries:
        print_summary(summary)

    OUT.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
