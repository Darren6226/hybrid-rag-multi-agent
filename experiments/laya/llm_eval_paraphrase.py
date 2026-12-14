"""Run the LLM baseline on the 100 paraphrase questions."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import llm_eval_v2 as ev  # noqa: E402

PARA = BASE_DIR / "routing_paraphrase_100.json"
OUT = BASE_DIR / "llm_eval_paraphrase_results.json"


def main():
    rows = json.loads(PARA.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = row.get("source", "paraphrase_100")
    print(f"loaded {len(rows)} paraphrase questions")
    summary = ev.evaluate(rows, "para_llm")
    ev.print_summary(summary)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
