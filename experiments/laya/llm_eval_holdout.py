"""LLM baseline on the 60 held-out paraphrases."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import llm_eval_v2 as ev  # noqa: E402

HOLDOUT = BASE_DIR / "routing_holdout_60.json"
OUT = BASE_DIR / "llm_eval_holdout_results.json"


def main():
    rows = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = "holdout_60"
    print(f"loaded {len(rows)} held-out questions")
    summary = ev.evaluate(rows, "holdout_llm")
    ev.print_summary(summary)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
