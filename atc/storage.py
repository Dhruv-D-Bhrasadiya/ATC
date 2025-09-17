import os
import json
from typing import Dict, Any

import pandas as pd


class ResultsStore:
    def __init__(self, base_dir: str = "data") -> None:
        self.base_dir = base_dir
        os.makedirs(self.base_dir, exist_ok=True)
        self.csv_path = os.path.join(self.base_dir, "results.csv")
        self.jsonl_path = os.path.join(self.base_dir, "results.jsonl")

    def append_record(self, record: Dict[str, Any]) -> None:
        # CSV append
        df = pd.DataFrame([record])
        if os.path.exists(self.csv_path):
            df.to_csv(self.csv_path, mode="a", header=False, index=False)
        else:
            df.to_csv(self.csv_path, index=False)
        # JSONL append
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_all(self) -> pd.DataFrame:
        if os.path.exists(self.csv_path):
            try:
                return pd.read_csv(self.csv_path)
            except Exception:
                pass
        # fallback to JSONL
        if os.path.exists(self.jsonl_path):
            rows = []
            with open(self.jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        continue
            if rows:
                return pd.DataFrame(rows)
        return pd.DataFrame()

    def to_csv_bytes(self, df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode("utf-8")

    def clear(self) -> None:
        for p in [self.csv_path, self.jsonl_path]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


