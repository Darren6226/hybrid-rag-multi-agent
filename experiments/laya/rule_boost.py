"""Offline rule-based post-processing on v2_base predictions."""

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "laya_eval_v4_results.json"

CODER_PATTERNS = [
    r"计算",
    r"用\s*python",
    r"用代码",
    r"编程",
    r"绘制",
    r"画一",
    r"画个",
    r"画图",
    r"柱状图",
    r"折线图",
    r"饼图",
    r"雷达图",
    r"趋势图",
    r"图表",
    r"(比较|对比).*(营收|收入|利润|增长|销量|份额|差距|差异|成本|投入)",
    r"求.*(增长率|比例|占比|差值|差额|总和|平均)",
    r"(计算|求|算出).*(增长率|比例|占比|差值|差额|总和|平均)",
    r"(增长率|复合年增长率|差值|差额).*(如何计算|怎么计算)",
    r"统计.*(汇总|分布|占比|增长率)",
    r"按.*(季度|月|年).*(汇总|统计)",
    r"(差异|差距).*(多大|多少|如何)",
    r"总和",
    r"数据.*分布",
    r"展示.*(图|趋势)",
]

CHAT_PATTERNS = [
    r"^(你好|您好|嗨|hi|hello)",
    r"谢谢|感谢",
    r"再见|拜拜|告辞",
    r"你是谁|你的身份|自我介绍|介绍你自己",
    r"(你|您|系统|平台).*(能做什么|有什么功能|有哪些功能|怎么用|如何使用|支持哪些|查询哪些信息|查哪些数据)",
    r"有哪些功能可以使用|功能.*使用",
    r"总结.*(对话|刚才)|我们.*聊了什么|我刚才.*(问|说)|概括.*对话",
    r"天气|几点|现在是什么时间",
    r"需要我帮忙|你的情况",
]

CODER_RE = [re.compile(p, re.I) for p in CODER_PATTERNS]
CHAT_RE = [re.compile(p, re.I) for p in CHAT_PATTERNS]


def override(question: str):
    text = question.strip()
    for pattern in CODER_RE:
        if pattern.search(text):
            return "coder"
    for pattern in CHAT_RE:
        if pattern.search(text):
            return "chat"
    return None


def summarize(details, label):
    total = len(details)
    correct = sum(1 for d in details if d["expected"] == d["predicted"])
    per_worker = {}
    for detail in details:
        stats = per_worker.setdefault(detail["expected"], {"total": 0, "correct": 0})
        stats["total"] += 1
        stats["correct"] += int(detail["expected"] == detail["predicted"])
    print(
        f"[{label}] accuracy={correct / total:.1%} ({correct}/{total})",
        flush=True,
    )
    for worker, stats in sorted(per_worker.items()):
        acc = stats["correct"] / stats["total"] if stats["total"] else 0
        print(f"  {worker:<9} {stats['correct']}/{stats['total']} = {acc:.1%}", flush=True)
    return {"label": label, "accuracy": correct / total, "per_worker": per_worker}


def main():
    summaries = json.loads(RESULTS.read_text(encoding="utf-8"))
    selected = [s for s in summaries if s["label"].endswith("_v2_base")]
    output = []

    for summary in selected:
        before = [dict(d) for d in summary["details"]]
        after = []
        overrides = []
        for detail in summary["details"]:
            new = dict(detail)
            forced = override(detail["question"])
            if forced and forced != detail["predicted"]:
                overrides.append((detail["question"], detail["predicted"], forced, detail["expected"]))
                new["predicted"] = forced
            after.append(new)

        print(f"\n=== {summary['label']} ===", flush=True)
        summarize(before, "before")
        summarize(after, "after")
        print(f"  overrides: {len(overrides)}", flush=True)
        for question, old, new, expected in overrides[:12]:
            print(f"    [{expected}] {question}: {old} -> {new}", flush=True)
        output.append(
            {
                "source": summary["label"],
                "before": summarize(before, "before"),
                "after": summarize(after, "after"),
                "overrides": len(overrides),
                "override_samples": overrides[:20],
            }
        )

    (BASE_DIR / "rule_boost_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nsaved to rule_boost_results.json")


if __name__ == "__main__":
    main()
