# Analyzes raw NEO predictions without modifying the original result file.
"""Analyze raw predictions without modifying them."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw_predictions.jsonl"
OUT = ROOT / "results" / "analysis.json"

def main():
    rows = [json.loads(x) for x in RAW.read_text(encoding="utf-8").splitlines() if x.strip()] if RAW.exists() else []
    usable = [r for r in rows if r.get("parsed_answer") in {"A", "B"}]
    groups = defaultdict(list)
    for r in rows: groups[r["condition"]].append(r)
    accuracy = {c: (sum(r.get("is_correct", False) for r in rs) / len(rs) if rs else None) for c, rs in sorted(groups.items())}
    total = sum(r.get("is_correct", False) for r in usable) / len(usable) if usable else None
    gap = None if any(accuracy.get(c) is None for c in ("S_A", "S_X", "D_A", "D_X")) else ((accuracy["S_A"]-accuracy["S_X"])+(accuracy["D_X"]-accuracy["D_A"]))/2
    result = {"samples_recorded": len(rows), "valid_outputs": len(usable), "invalid_outputs": len(rows)-len(usable), "accuracy_by_condition": accuracy, "overall_accuracy": total, "consistency_gap_G": gap}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
