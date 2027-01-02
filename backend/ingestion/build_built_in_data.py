"""Packs processed label passages into the small data file that ships with the app.

usage: python build_built_in_data.py chunks.json vectors.npy   (one vector per passage, same order)
"""
import gzip
import json
import re
import sys
import uuid
from pathlib import Path

import numpy as np

FIELDS = ("content", "source", "drug_name", "generic_name", "section", "canonical_section", "authority", "label_version", "effective_date")
OUT = Path(__file__).resolve().parents[1] / "built_in_data"


def without_made_up_names(chunk):
    """Ingestion adds "Warfarin-Forte", "Warfarin-Ds" and so on to the heading. No such products exist."""
    heading, rest = chunk["content"].split(" | ", 1)
    heading = re.sub(rf"(?:, )?{re.escape(chunk['drug_name'])}-(?:Ds|Forte|Sr|Er)(?=[,)])", "", heading, flags=re.I)
    return heading.replace("(, ", "(").replace(" ()", "") + " | " + rest


chunks, vectors = json.load(open(sys.argv[1], encoding="utf-8")), np.load(sys.argv[2])
assert len(chunks) == len(vectors)
rows = {}
for chunk, vector in zip(chunks, vectors):  # same id rule as pipeline/uploader.py
    key = f"{chunk['drug_name'].lower()}_{chunk['section'].lower()}_{chunk['chunk_index']}"
    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, key))
    rows[chunk_id] = ({**{f: chunk.get(f) for f in FIELDS}, "content": without_made_up_names(chunk), "drug": chunk["drug_name"], "chunk_id": chunk_id}, vector)
rows = dict(sorted(rows.items()))  # BuiltInLabels relies on id order
OUT.mkdir(exist_ok=True)
with gzip.open(OUT / "labels.json.gz", "wt", encoding="utf-8") as f:
    json.dump([payload for payload, _ in rows.values()], f)
np.save(OUT / "vectors.npy", np.stack([v for _, v in rows.values()]).astype("float16"))
print(len(rows), "passages,", len({p["drug_name"] for p, _ in rows.values()}), "drugs")
