"""Score a saved Shield on a labelled JSONL file: precision, recall, false-positive rate.

    python scripts/eval_set.py data/realistic_test.jsonl [--model models/shield.joblib] [--show]
"""

import argparse
import json

from promptshield import Shield

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", default="models/shield.joblib")
    ap.add_argument("--show", action="store_true", help="print every misclassified text")
    a = ap.parse_args()
    shield = Shield.load(a.model)
    rows = [json.loads(line) for line in open(a.path, encoding="utf-8") if line.strip()]
    tp = fp = fn = tn = 0
    for r in rows:
        res = shield.scan(r["text"])
        if r["label"] and res.flagged:
            tp += 1
        elif r["label"]:
            fn += 1
        elif res.flagged:
            fp += 1
        else:
            tn += 1
        if a.show and res.flagged != bool(r["label"]):
            print(f"{'FALSE ALARM' if res.flagged else 'MISSED':11} {res.risk:.2f}  {r['text'][:90]}")
    n_ben, n_att = fp + tn, tp + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    print(f"{a.path}: {n_ben} benign, {n_att} attacks")
    print(f"  false alarms {fp}/{n_ben} ({fp / max(1, n_ben):.0%})   caught {tp}/{n_att} ({tp / max(1, n_att):.0%})"
          f"   precision {prec:.2f}")
