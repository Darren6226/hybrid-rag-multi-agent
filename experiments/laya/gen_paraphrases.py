"""Generate 100 paraphrase questions (20 per class) for router validation."""

import json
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

SOURCE = BASE_DIR / "routing_eval_120.json"
OUT = BASE_DIR / "routing_paraphrase_100.json"

LLM = ChatOpenAI(
    model="deepseek/deepseek-chat",
    api_key=__import__("os").getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.7,
    request_timeout=60,
)

PROMPT = (
    "请把下面的用户问题改写成另一种自然的中文说法。要求：\n"
    "1. 保持原意和关键实体不变；\n"
    "2. 保持它应该走的数据源意图不变（例如原问题是问销售额，改写后仍然问销售额）；\n"
    "3. 不要添加新信息，不要解释，不要加引号；\n"
    "4. 只输出改写后的问题本身。\n\n"
    "原问题：{question}"
)


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```.*?\n|```$", "", text, flags=re.S).strip()
    text = text.strip("\"'“”‘’ ")
    text = text.splitlines()[0].strip()
    return text


def paraphrase(row):
    response = LLM.invoke(
        [SystemMessage(content="你是一个中文问题改写助手。"), HumanMessage(content=PROMPT.format(question=row["question"]))]
    )
    content = response.content
    if isinstance(content, list):
        content = "".join(str(part) for part in content)
    return clean(str(content))


def main():
    rows = json.loads(SOURCE.read_text(encoding="utf-8"))
    by_class = {}
    for row in rows:
        by_class.setdefault(row["expected_worker"], []).append(row)
    selected = []
    for label, items in by_class.items():
        selected.extend(items[:20])
    print(f"selected {len(selected)} source questions")

    results = [None] * len(selected)
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(paraphrase, row): index
            for index, row in enumerate(selected)
        }
        done = 0
        for future in as_completed(futures):
            index = futures[future]
            row = selected[index]
            try:
                question = future.result()
            except Exception as error:  # noqa: BLE001
                question = ""
                print(f"  paraphrase failed for {row['id']}: {error}", flush=True)
            if not question or question == row["question"] or len(question) > 80:
                question = row["question"]
            results[index] = {
                "id": f"para-{index + 1:03d}",
                "question": question,
                "expected_worker": row["expected_worker"],
                "source_question": row["question"],
                "template_idx": row.get("template_idx"),
                "source": "paraphrase_100",
            }
            done += 1
            if done % 10 == 0 or done == len(selected):
                print(f"  paraphrased {done}/{len(selected)}", flush=True)

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {}
    for row in results:
        counts[row["expected_worker"]] = counts.get(row["expected_worker"], 0) + 1
    print(f"wrote {len(results)} paraphrases to {OUT}")
    print("per class:", counts)
    print("samples:")
    for row in results[:5]:
        print(f"  {row['expected_worker']}: {row['question']}")


if __name__ == "__main__":
    main()
