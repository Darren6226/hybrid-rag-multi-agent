"""Validate compact_256 Laya on the 100 paraphrase questions."""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import laya_eval_v3 as v3  # noqa: E402

PARA = BASE_DIR / "routing_paraphrase_100.json"
OUT = BASE_DIR / "laya_eval_paraphrase_results.json"


def main():
    import laya

    rows = json.loads(PARA.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = row.get("source", "paraphrase_100")

    print(f"loading {v3.MODEL_PATH} ...")
    agent = laya.Agent(str(v3.MODEL_PATH))
    agent.predict(
        "小米有哪些合作伙伴",
        {"route": {"type": "choice", "instructions": v3.COMPACT_INSTRUCTIONS, "criteria": v3.COMPACT_CRITERIA}},
    )

    summary = v3.evaluate(
        agent,
        rows,
        v3.COMPACT_CRITERIA,
        v3.COMPACT_INSTRUCTIONS,
        256,
        "para_compact_256",
        0.958,
    )
    v3.print_summary(summary)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
