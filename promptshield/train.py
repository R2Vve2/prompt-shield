"""Train, tune and evaluate the shield.

    python scripts/download_data.py                 # deepset/prompt-injections (Apache-2.0)
    python -m promptshield.train                    # -> models/shield.joblib + reports/metrics.json

Tuning uses 5-fold cross-validated predictions on the training split only (rule weight and
decision threshold are chosen to maximise F1 there); the test split is touched once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .detector import Shield, build_classifier
from .rules import rule_hits, rule_score


def read_jsonl(path) -> tuple[list[str], list[int]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]


def metrics(y, scores, threshold) -> dict:
    pred = (np.asarray(scores) >= threshold).astype(int)
    out = {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
           "f1": f1_score(y, pred), "threshold": threshold}
    if len(set(y)) > 1:
        out["roc_auc"] = roc_auc_score(y, scores)
    return {k: round(float(v), 4) for k, v in out.items()}


def cv_model_scores(texts, labels, folds=5, seed=0) -> np.ndarray:
    scores = np.zeros(len(texts))
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    X, y = np.array(texts, dtype=object), np.array(labels)
    for tr, te in skf.split(X, y):
        m = build_classifier().fit(list(X[tr]), y[tr])
        scores[te] = m.predict_proba(list(X[te]))[:, 1]
    return scores


def tune(rules, model, y) -> tuple[float, float, float]:
    best = (0.0, 0.5, 0.5)
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        fused = 1 - (1 - w * rules) * (1 - model)
        for t in np.arange(0.2, 0.81, 0.05):
            f1 = f1_score(y, (fused >= t).astype(int))
            if f1 > best[0]:
                best = (f1, w, round(float(t), 2))
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["data/deepset_train.jsonl", "data/seed.jsonl"])
    ap.add_argument("--test", default="data/deepset_test.jsonl")
    ap.add_argument("--model-out", default="models/shield.joblib")
    ap.add_argument("--report", default="reports/metrics.json")
    a = ap.parse_args(argv)

    texts, labels = [], []
    for p in a.train:
        t, lab = read_jsonl(p)
        texts += t
        labels += lab
    y = np.array(labels)
    rules_tr = np.array([rule_score(rule_hits(t)) for t in texts])
    model_tr = cv_model_scores(texts, labels)
    f1, w, thr = tune(rules_tr, model_tr, y)
    print(f"tuned on {len(texts)} training texts (5-fold CV): rule_weight={w}, threshold={thr}, cv F1={f1:.3f}")

    shield = Shield.train(texts, labels, threshold=thr, rule_weight=w)
    shield.save(a.model_out)

    tx, ty = read_jsonl(a.test)
    r_te = np.array([rule_score(rule_hits(t)) for t in tx])
    m_te = shield.model_scores(tx)
    fused = shield.scan_batch(tx)
    report = {
        "train_size": len(texts), "test_size": len(tx), "rule_weight": w, "threshold": thr,
        "test": {"rules_only": metrics(ty, r_te, 0.5), "classifier_only": metrics(ty, m_te, 0.5),
                 "shield (rules + classifier)": metrics(ty, fused, thr)},
    }
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2))
    print(f"\nHeld-out test set ({len(tx)} texts):\n")
    print("| Detector | Precision | Recall | F1 | ROC-AUC |\n|---|---|---|---|---|")
    for name, m in report["test"].items():
        print(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m.get('roc_auc', 0):.3f} |")


if __name__ == "__main__":
    main()
