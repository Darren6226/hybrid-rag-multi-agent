"""Plan A: LLM routing baseline on the same 120 + 25 question sets."""

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv(PROJECT_ROOT / ".env")

# DashScope 免费额度耗尽、SenseNova key 401、ModelScope 模型 ID 无效；
# OpenRouter 的 deepseek-chat 已验证可用（$5 余额）。
LLM = ChatOpenAI(
    model="deepseek/deepseek-chat",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    request_timeout=60,
)
EVAL_120 = BASE_DIR / "routing_eval_120.json"
LEGACY_25 = PROJECT_ROOT / "benchmark_data" / "routing_test_data.json"
OUT = BASE_DIR / "llm_eval_v2_results.json"

VALID_LABELS = {"结构化查询", "图谱关系检索", "向量文档检索", "闲聊", "代码计算"}
ZH_TO_EN = {
    "结构化查询": "sqler",
    "图谱关系检索": "graph_kg",
    "向量文档检索": "vec_kg",
    "闲聊": "chat",
    "代码计算": "coder",
}

SYSTEM_PROMPT = (
    "你是路由分类器。根据用户问题选择最合适的数据源，只输出一个 JSON 对象，"
    '格式为 {"route": "标签"}，不要解释。\n'
    "可选标签：结构化查询、图谱关系检索、向量文档检索、闲聊、代码计算。\n"
    "路由规则：\n"
    "- 结构化查询：问具体数值、金额、销量、份额、利润率、客户名单、排名、统计汇总。\n"
    "- 图谱关系检索：问实体之间的关系，如合作伙伴、供应商、竞争对手、子公司、投资、业务地区、供应链关系。\n"
    "- 向量文档检索：问技术细节、产品特点、战略描述、原因、背景、论文方法。\n"
    "- 闲聊：问候、感谢、告别、自我介绍、总结对话、与知识库无关的元问题。\n"
    "- 代码计算：明确要求用代码计算、推导、生成图表、统计分析。\n"
    "判断原则：问关系选图谱；问细节选向量；问数字选结构化；问计算或画图选代码；问候闲聊选闲聊。\n"
    "示例：\n"
    "「小米的销售额是多少」→ 结构化查询\n"
    "「小米有哪些合作伙伴」→ 图谱关系检索\n"
    "「小米的快充技术有什么特点」→ 向量文档检索\n"
    "「你好」→ 闲聊\n"
    "「计算小米和华为的营收增长率」→ 代码计算"
)


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)


def _parse_route(text: str):
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*?\}", text, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    route = data.get("route") if isinstance(data, dict) else None
    return route if route in VALID_LABELS else None


def classify(question: str):
    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]
    last_text = ""
    for attempt in range(3):
        try:
            response = LLM.invoke(messages)
        except Exception as error:  # noqa: BLE001 - keep the benchmark running
            last_text = f"{type(error).__name__}: {error}"
            time.sleep(2 * (attempt + 1))
            continue
        last_text = _content_to_text(response.content)
        route = _parse_route(last_text)
        if route:
            return route, attempt
    return None, last_text


def load_rows(path: Path, source: str):
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = source
    return rows


def evaluate(rows, label):
    results = [None] * len(rows)
    start = time.perf_counter()

    def work(index, question):
        t0 = time.perf_counter()
        route, raw = classify(question)
        return index, route, (time.perf_counter() - t0) * 1000, raw

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(work, i, row["question"]): i
            for i, row in enumerate(rows)
        }
        done = 0
        for future in as_completed(futures):
            index, route, latency_ms, raw = future.result()
            row = rows[index]
            predicted = ZH_TO_EN.get(route, route)
            results[index] = {
                "id": row.get("id"),
                "question": row["question"],
                "expected": row["expected_worker"],
                "predicted": predicted,
                "predicted_zh": route,
                "correct": predicted == row["expected_worker"],
                "latency_ms": latency_ms,
                "raw": None if route else raw[:200],
                "source": row["source"],
            }
            done += 1
            if done % 10 == 0 or done == len(rows):
                print(f"  {label}: {done}/{len(rows)}", flush=True)

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    per_worker = {}
    for r in results:
        stats = per_worker.setdefault(r["expected"], {"total": 0, "correct": 0})
        stats["total"] += 1
        stats["correct"] += int(r["correct"])
    confusion = {}
    for r in results:
        key = f"{r['expected']}->{r['predicted']}"
        confusion[key] = confusion.get(key, 0) + 1

    return {
        "label": label,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0,
        "avg_latency_ms": sum(r["latency_ms"] for r in results) / total if total else 0,
        "invalid": sum(1 for r in results if not r["predicted_zh"]),
        "per_worker": per_worker,
        "confusion": confusion,
        "details": results,
    }


def print_summary(summary):
    print(
        f"\n[{summary['label']}] accuracy={summary['accuracy']:.1%} "
        f"({summary['correct']}/{summary['total']}) "
        f"avg={summary['avg_latency_ms']:.0f}ms invalid={summary['invalid']}",
        flush=True,
    )
    for worker, stats in sorted(summary["per_worker"].items()):
        acc = stats["correct"] / stats["total"] if stats["total"] else 0
        print(f"  {worker:<9} {stats['correct']}/{stats['total']} = {acc:.1%}", flush=True)
    print("  confusion:", summary["confusion"], flush=True)


def main():
    model_name = getattr(LLM, "model_name", getattr(LLM, "model", "unknown"))
    print(f"LLM backend: {model_name}")
    eval_120 = load_rows(EVAL_120, "template_120")
    legacy_25 = load_rows(LEGACY_25, "legacy_25")
    summaries = [
        evaluate(eval_120, "120_llm"),
        evaluate(legacy_25, "25_llm"),
    ]
    for summary in summaries:
        print_summary(summary)
    OUT.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
