"""Cleaning label text must never change a number in it."""
import gzip
import json
import re
from pathlib import Path

import pytest

from app.preprocessor import clean_chunk_content

LABELS = Path(__file__).parents[1] / "built_in_data" / "labels.json.gz"


@pytest.mark.parametrize("text", [
    "2.5 mg once daily", "10 mg twice daily", "Start at 0.5 to 1 mg daily.", "serum potassium ≤5.0 mEq/L", "INR 2.0-3.0",
    "-0.9 change from baseline", "2.5 mg Tablets\n25 mg Tablets", "eGFR < 30\neGFR > 30",
])
def test_amounts_are_kept(text):
    assert clean_chunk_content(text) == text


def test_layout_is_still_cleaned():
    text = "1. Hypersensitivity\n- Asthma\n* Asthma.\nAvoid use [see Warnings (5.1)]"
    assert clean_chunk_content(text) == "• Hypersensitivity\n• Asthma\nAvoid use"


def test_no_decimal_is_lost_from_the_built_in_labels():
    data = json.loads(gzip.decompress(LABELS.read_bytes()))
    rows = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))

    def decimals(text):
        # Cross-references and repeated lines are removed on purpose
        text = re.sub(r"\[see[^\]]*\]|\(see[^)]*\)|\b(?:section|table|figure)\s+[\d.]+", "", text, flags=re.I)
        return set(re.findall(r"\d+\.\d+", text))

    for row in rows:
        text = row.get("payload", row)["content"]
        assert decimals(text) <= set(re.findall(r"\d+\.\d+", clean_chunk_content(text))), row
