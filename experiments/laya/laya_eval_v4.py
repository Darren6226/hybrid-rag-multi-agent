"""Targeted coder/chat improvement for Laya compact routing."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import laya_eval_v3 as v3  # noqa: E402

TEMPLATES = BASE_DIR / "routing_eval_120.json"
PARAPHRASES = BASE_DIR / "routing_paraphrase_100.json"
LEGACY = v3.PROJECT_ROOT / "benchmark_data" / "routing_test_data.json"
OUT = BASE_DIR / "laya_eval_v4_results.json"

CRITERIA_V2 = {
    "结构化查询": "查数值、销量、份额、利润、客户、排名；不做计算或画图",
    "图谱关系检索": "合作、供应、竞争、子公司、业务地区；问实体关系",
    "向量文档检索": "技术细节、产品特点、战略、论文方法；问描述",
    "闲聊": "问候、感谢、告别、自我介绍、功能、身份、使用方法、总结对话",
    "代码计算": (
        "计算、比较、求差值或比例或增长率、编程、统计汇总、"
        "绘制图表（柱状图、折线图、饼图、雷达图、趋势图）"
    ),
}
INSTRUCTIONS_BASE = "根据问题选择最合适的数据源。"
INSTRUCTIONS_FEWSHOT = (
    INSTRUCTIONS_BASE
    + "\n示例：\n"
    "「小米销售额是多少」→ 结构化查询\n"
    "「比较小米和华为的营收增长」→ 代码计算\n"
    "「画五家公司份额柱状图」→ 代码计算\n"
    "「你好」→ 闲聊\n"
    "「你有哪些功能」→ 闲聊\n"
    "「小米快充技术有什么特点」→ 向量文档检索\n"
    "「小米有哪些合作伙伴」→ 图谱关系检索\n"
)


def load(path: Path, source: str):
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = row.get("source", source)
    return rows


def main():
    import laya

    datasets = [
        ("paraphrase100", load(PARAPHRASES, "paraphrase_100"), 0.91),
        ("template120", load(TEMPLATES, "template_120"), 0.958),
        ("legacy25", load(LEGACY, "legacy_25"), 0.80),
    ]

    print(f"loading {v3.MODEL_PATH} ...")
    agent = laya.Agent(str(v3.MODEL_PATH))
    agent.predict(
        "小米有哪些合作伙伴",
        {"route": {"type": "choice", "instructions": INSTRUCTIONS_BASE, "criteria": CRITERIA_V2}},
    )

    variants = [
        ("v2_base", INSTRUCTIONS_BASE),
        ("v2_fewshot", INSTRUCTIONS_FEWSHOT),
    ]

    summaries = []
    for name, instructions in variants:
        for dataset_name, rows, llm_acc in datasets:
            summaries.append(
                v3.evaluate(
                    agent,
                    rows,
                    CRITERIA_V2,
                    instructions,
                    256,
                    f"{dataset_name}_{name}",
                    llm_acc,
                )
            )

    for summary in summaries:
        v3.print_summary(summary)

    OUT.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
