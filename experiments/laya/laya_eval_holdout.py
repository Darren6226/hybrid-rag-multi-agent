"""Held-out validation: Laya v2 criteria + rule post-processing."""

import collections
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import laya_eval_v3 as v3  # noqa: E402
import laya_eval_v4 as v4  # noqa: E402
import rule_boost as rb  # noqa: E402

HOLDOUT = BASE_DIR / "routing_holdout_60.json"
OUT = BASE_DIR / "laya_eval_holdout_results.json"


def apply_rules(summary, llm_acc):
    details = []
    overrides = []
    for detail in summary["details"]:
        new = dict(detail)
        forced = rb.override(detail["question"])
        if forced and forced != detail["predicted"]:
            overrides.append((detail["question"], detail["predicted"], forced, detail["expected"]))
            new["predicted"] = forced
            new["confidence"] = 1.0
            new["correct"] = forced == detail["expected"]
        details.append(new)

    total = len(details)
    correct = sum(1 for d in details if d["correct"])
    per_worker = {}
    for detail in details:
        stats = per_worker.setdefault(detail["expected"], {"total": 0, "correct": 0})
        stats["total"] += 1
        stats["correct"] += int(detail["correct"])
    confusion = collections.Counter((d["expected"], d["predicted"]) for d in details)
    gating = {}
    for threshold in (0.5, 0.6, 0.7, 0.8):
        accepted = [d for d in details if d["confidence"] is not None and d["confidence"] >= threshold]
        coverage = len(accepted) / total
        accepted_acc = sum(1 for d in accepted if d["correct"]) / len(accepted) if accepted else 0.0
        hybrid = coverage * accepted_acc + (1 - coverage) * llm_acc
        gating[str(threshold)] = {
            "coverage": coverage,
            "accepted_accuracy": accepted_acc,
            "hybrid_accuracy": hybrid,
        }

    return {
        "label": summary["label"] + "_rules",
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "per_worker": per_worker,
        "confusion": {f"{e}->{p}": c for (e, p), c in confusion.items()},
        "gating": gating,
        "overrides": overrides,
    }


def print_summary(summary):
    print(
        f"[{summary['label']}] accuracy={summary['accuracy']:.1%} "
        f"({summary['correct']}/{summary['total']}) overrides={len(summary['overrides'])}",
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


def main():
    import laya

    rows = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    for row in rows:
        row["source"] = "holdout_60"

    print(f"loading {v3.MODEL_PATH} ...")
    agent = laya.Agent(str(v3.MODEL_PATH))
    agent.predict(
        "小米有哪些合作伙伴",
        {"route": {"type": "choice", "instructions": v4.INSTRUCTIONS_BASE, "criteria": v4.CRITERIA_V2}},
    )

    before = v3.evaluate(
        agent,
        rows,
        v4.CRITERIA_V2,
        v4.INSTRUCTIONS_BASE,
        256,
        "holdout_laya_v2",
        0.91,
    )
    after = apply_rules(before, 0.91)

    v3.print_summary(before)
    print_summary(after)
    print("  override samples:")
    for question, old, new, expected in after["overrides"][:15]:
        print(f"    [{expected}] {question}: {old} -> {new}", flush=True)

    OUT.write_text(
        json.dumps({"before": before, "after": after}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"\nresults saved to {OUT}")


if __name__ == "__main__":
    main()
