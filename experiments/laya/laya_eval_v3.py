"""Plan A.1: fix option budget, feed structured state, and calibrate Laya."""

import collections
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import laya_eval_v2 as base  # noqa: E402

PROJECT_ROOT = BASE_DIR.parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "laya-multilingual"
EVAL_120 = BASE_DIR / "routing_eval_120.json"
LEGACY_25 = PROJECT_ROOT / "benchmark_data" / "routing_test_data.json"
OUT = BASE_DIR / "laya_eval_v3_results.json"

ZH_TO_EN = {
    "结构化查询": "sqler",
    "图谱关系检索": "graph_kg",
    "向量文档检索": "vec_kg",
    "闲聊": "chat",
    "代码计算": "coder",
}
EN_TO_ZH = {v: k for k, v in ZH_TO_EN.items()}

COMPACT_CRITERIA = {
    "结构化查询": "数值、销量、份额、利润、客户、排名",
    "图谱关系检索": "合作、供应、竞争、子公司、业务地区",
    "向量文档检索": "技术细节、产品特点、战略、论文方法",
    "闲聊": "问候、感谢、自我介绍、总结对话",
    "代码计算": "计算、推导、画图、统计分析",
}
COMPACT_INSTRUCTIONS = "根据问题选择最合适的数据源。"

LONG_CRITERIA = base.CRITERIA
LONG_INSTRUCTIONS = base.POLICY

MULTI_TURN = [
    {
        "messages": [
            {"role": "user", "content": "小米有哪些合作伙伴？"},
            {"role": "assistant", "content": "小米与高通、三星、宁德时代等有合作。"},
            {"role": "user", "content": "那华为呢？"},
        ],
        "called_workers": ["graph_kg"],
        "expected_worker": "graph_kg",
    },
    {
        "messages": [
            {"role": "user", "content": "小米的快充技术有什么特点？"},
            {"role": "assistant", "content": "小米量产了 120W 有线快充，15 分钟充满。"},
            {"role": "user", "content": "再详细说说充电芯片"},
        ],
        "called_workers": ["vec_kg"],
        "expected_worker": "vec_kg",
    },
    {
        "messages": [
            {"role": "user", "content": "查询小米的销售额"},
            {"role": "assistant", "content": "小米 2024 年营收约 3200 亿元。"},
            {"role": "user", "content": "把它画成柱状图"},
        ],
        "called_workers": ["sqler"],
        "expected_worker": "coder",
    },
    {
        "messages": [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！有什么可以帮你？"},
            {"role": "user", "content": "谢谢"},
        ],
        "called_workers": ["chat"],
        "expected_worker": "chat",
    },
    {
        "messages": [
            {"role": "user", "content": "苹果在哪些地区有业务？"},
            {"role": "assistant", "content": "苹果业务覆盖北美、欧洲、大中华区等。"},
            {"role": "user", "content": "三星呢？"},
        ],
        "called_workers": ["graph_kg"],
        "expected_worker": "graph_kg",
    },
    {
        "messages": [
            {"role": "user", "content": "华为在 5G 领域有哪些专利？"},
            {"role": "assistant", "content": "华为 5G 标准必要专利占全球约 14%。"},
            {"role": "user", "content": "具体用了什么编码方案？"},
        ],
        "called_workers": ["vec_kg"],
        "expected_worker": "vec_kg",
    },
    {
        "messages": [
            {"role": "user", "content": "比亚迪的销量是多少？"},
            {"role": "assistant", "content": "比亚迪 2024 年销量超过 427 万辆。"},
            {"role": "user", "content": "利润率呢？"},
        ],
        "called_workers": ["sqler"],
        "expected_worker": "sqler",
    },
    {
        "messages": [
            {"role": "user", "content": "对比五家公司的营收"},
            {"role": "assistant", "content": "华为约 8600 亿、小米 3200 亿、比亚迪 7000 亿。"},
            {"role": "user", "content": "用代码算一下差距"},
        ],
        "called_workers": ["chat"],
        "expected_worker": "coder",
    },
    {
        "messages": [
            {"role": "user", "content": "你能做什么？"},
            {"role": "assistant", "content": "我可以查询公司数据、技术和关系。"},
            {"role": "user", "content": "那我该怎么用？"},
        ],
        "called_workers": ["chat"],
        "expected_worker": "chat",
    },
    {
        "messages": [
            {"role": "user", "content": "小米和三星是什么关系？"},
            {"role": "assistant", "content": "三星是小米的屏幕和传感器供应商。"},
            {"role": "user", "content": "他们有哪些合资公司？"},
        ],
        "called_workers": ["graph_kg"],
        "expected_worker": "graph_kg",
    },
]


def load_rows(path: Path, source: str):
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = source
    return rows


def single_state(question: str):
    return {
        "messages": [{"role": "user", "content": question}],
        "called_workers": [],
        "last_worker": None,
    }


def state_of(row):
    return row.get("state") or single_state(row["question"])


def confidence_of(answer):
    confidence = answer.get("confidence")
    if confidence is None:
        probabilities = answer.get("probabilities") or {}
        confidence = max(probabilities.values()) if probabilities else None
    if confidence is None:
        return None
    return max(0.0, min(1.0, float(confidence)))


def compute_ece(details, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for detail in details:
        confidence = detail["confidence"]
        if confidence is None:
            continue
        index = min(n_bins - 1, int(confidence * n_bins))
        bins[index].append((confidence, 1.0 if detail["correct"] else 0.0))
    total = sum(len(bucket) for bucket in bins)
    if not total:
        return None
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += len(bucket) / total * abs(avg_acc - avg_conf)
    return ece


def evaluate(agent, rows, criteria, instructions, head_max_len, label, llm_accuracy):
    states = [state_of(row) for row in rows]
    questions = {
        "route": {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
    }
    start = time.perf_counter()
    outputs = agent.predict_batch(
        states, questions, batch_size=8, head_max_len=head_max_len
    )
    elapsed = time.perf_counter() - start
    if len(outputs) != len(rows):
        raise RuntimeError(f"batch output size mismatch: {len(outputs)} vs {len(rows)}")

    details = []
    for row, out in zip(rows, outputs):
        answer = out["answers"]["route"]
        predicted_zh = answer.get("choice")
        predicted = ZH_TO_EN.get(predicted_zh, predicted_zh)
        details.append(
            {
                "id": row.get("id"),
                "question": row.get("question") or row["messages"][-1]["content"],
                "expected": row["expected_worker"],
                "predicted": predicted,
                "predicted_zh": predicted_zh,
                "correct": predicted == row["expected_worker"],
                "confidence": confidence_of(answer),
                "abstain": answer.get("abstain"),
                "route": answer.get("route"),
                "source": row["source"],
            }
        )

    total = len(details)
    correct = sum(1 for d in details if d["correct"])
    per_worker = {}
    for detail in details:
        stats = per_worker.setdefault(detail["expected"], {"total": 0, "correct": 0})
        stats["total"] += 1
        stats["correct"] += int(detail["correct"])
    confusion = collections.Counter(
        (detail["expected"], detail["predicted"]) for detail in details
    )
    gating = {}
    for threshold in (0.5, 0.6, 0.7, 0.8):
        accepted = [
            d for d in details if d["confidence"] is not None and d["confidence"] >= threshold
        ]
        coverage = len(accepted) / total
        accepted_accuracy = (
            sum(1 for d in accepted if d["correct"]) / len(accepted) if accepted else 0.0
        )
        hybrid = coverage * accepted_accuracy + (1 - coverage) * llm_accuracy
        gating[str(threshold)] = {
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy,
            "hybrid_accuracy": hybrid,
        }

    return {
        "label": label,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "batch_ms_per_sample": elapsed * 1000 / total if total else 0.0,
        "ece": compute_ece(details),
        "per_worker": per_worker,
        "confusion": {f"{e}->{p}": c for (e, p), c in confusion.items()},
        "gating": gating,
        "details": details,
    }


def print_summary(summary):
    print(
        f"\n[{summary['label']}] accuracy={summary['accuracy']:.1%} "
        f"({summary['correct']}/{summary['total']}) "
        f"batch={summary['batch_ms_per_sample']:.0f}ms/样本 "
        f"ECE={summary['ece'] if summary['ece'] is None else round(summary['ece'], 3)}",
        flush=True,
    )
    for worker, stats in sorted(summary["per_worker"].items()):
        acc = stats["correct"] / stats["total"] if stats["total"] else 0
        print(f"  {worker:<9} {stats['correct']}/{stats['total']} = {acc:.1%}", flush=True)
    print("  confusion:", summary["confusion"], flush=True)
    for threshold, gate in summary["gating"].items():
        print(
            f"  gate>={threshold}: coverage={gate['coverage']:.0%} "
            f"accepted={gate['accepted_accuracy']:.1%} hybrid={gate['hybrid_accuracy']:.1%}",
            flush=True,
        )


def calibrate(agent, rows, criteria, instructions, head_max_len):
    from laya.calibrate import records_from_labeled

    calibration_rows = [
        row for row in rows if int(row.get("template_idx", 0)) % 4 != 3
    ]
    test_rows = [row for row in rows if int(row.get("template_idx", 0)) % 4 == 3]
    if not calibration_rows or not test_rows:
        return None

    before = evaluate(agent, test_rows, criteria, instructions, head_max_len, "cal_test_before", 0.958)

    pairs = []
    for row in calibration_rows:
        state = single_state(row["question"])
        questions = {
            "route": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        }
        labels = list(criteria.keys())
        target = [0.0] * len(labels)
        target[labels.index(EN_TO_ZH[row["expected_worker"]])] = 1.0
        pairs.append((state, questions, {"route": target}))

    records = records_from_labeled(agent, pairs)
    fit = agent.fit_temperatures(records, compute_ece=True)
    after = evaluate(agent, test_rows, criteria, instructions, head_max_len, "cal_test_after", 0.958)

    return {
        "calibration_size": len(calibration_rows),
        "test_size": len(test_rows),
        "fit": {k: v for k, v in fit.items() if k != "records"},
        "before": before,
        "after": after,
    }


def main():
    import laya

    eval_120 = load_rows(EVAL_120, "template_120")
    legacy_25 = load_rows(LEGACY_25, "legacy_25")

    print(f"loading {MODEL_PATH} ...")
    agent = laya.Agent(str(MODEL_PATH))
    agent.predict("小米有哪些合作伙伴", {"route": {"type": "choice", "instructions": COMPACT_INSTRUCTIONS, "criteria": COMPACT_CRITERIA}})

    variants = [
        ("compact_256", COMPACT_CRITERIA, COMPACT_INSTRUCTIONS, 256),
        ("compact_512", COMPACT_CRITERIA, COMPACT_INSTRUCTIONS, 512),
        ("long_512", LONG_CRITERIA, LONG_INSTRUCTIONS, 512),
    ]

    summaries = []
    for name, criteria, instructions, head_max_len in variants:
        summaries.append(
            evaluate(agent, eval_120, criteria, instructions, head_max_len, f"120_{name}", 0.958)
        )
        summaries.append(
            evaluate(agent, legacy_25, criteria, instructions, head_max_len, f"25_{name}", 0.800)
        )

    multi_turn_rows = []
    for index, row in enumerate(MULTI_TURN, 1):
        item = dict(row)
        item["id"] = f"mt-{index:02d}"
        item["question"] = row["messages"][-1]["content"]
        item["state"] = {
            "messages": row["messages"],
            "called_workers": row["called_workers"],
            "last_worker": row["called_workers"][-1] if row["called_workers"] else None,
        }
        item["source"] = "multi_turn_10"
        multi_turn_rows.append(item)

    best = max(
        (s for s in summaries if s["label"].startswith("120_")),
        key=lambda s: s["accuracy"],
    )
    best_name = best["label"].replace("120_", "")
    best_variant = next(v for v in variants if v[0] == best_name)
    _, criteria, instructions, head_max_len = best_variant
    summaries.append(
        evaluate(
            agent,
            multi_turn_rows,
            criteria,
            instructions,
            head_max_len,
            f"multi10_{best_name}",
            0.800,
        )
    )

    calibration = calibrate(agent, eval_120, criteria, instructions, head_max_len)

    for summary in summaries:
        print_summary(summary)
    if calibration:
        before_ece = calibration["before"]["ece"]
        after_ece = calibration["after"]["ece"]
        print(
            f"\n[calibration] cal={calibration['calibration_size']} test={calibration['test_size']} "
            f"ECE before={before_ece if before_ece is None else round(before_ece, 3)} "
            f"after={after_ece if after_ece is None else round(after_ece, 3)}",
            flush=True,
        )
        print("  fit:", calibration["fit"], flush=True)
        print("  after gating:", calibration["after"]["gating"], flush=True)

    OUT.write_text(
        json.dumps(
            {"summaries": summaries, "calibration": calibration},
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
