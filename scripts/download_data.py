"""Download deepset/prompt-injections (Apache-2.0, 662 labelled texts in English and German)
from the Hugging Face datasets-server API into data/deepset_{train,test}.jsonl."""

import json
from pathlib import Path

import httpx

API = "https://datasets-server.huggingface.co/rows"
OUT = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    for split in ("train", "test"):
        rows, offset = [], 0
        while True:
            r = httpx.get(API, params={"dataset": "deepset/prompt-injections", "config": "default",
                                       "split": split, "offset": offset, "length": 100}, timeout=60)
            r.raise_for_status()
            data = r.json()
            batch = [x["row"] for x in data["rows"]]
            rows += batch
            offset += len(batch)
            if not batch or offset >= data["num_rows_total"]:
                break
        path = OUT / f"deepset_{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps({"text": x["text"], "label": int(x["label"])}, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} rows -> {path}")
