"""The label data that ships with the app, and the small store that reads it."""
import re

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.infrastructure.vector_db import BuiltInLabels, QdrantAdapter

DRUGS = ["Warfarin", "Ibuprofen", "Insulin aspart"]


@pytest.fixture(scope="module")
def labels():
    return BuiltInLabels("labels")


def test_lookups_match_qdrant(labels):
    picked = [i for i, row in enumerate(labels._rows) if row["drug_name"] in DRUGS]
    qdrant = QdrantClient(":memory:")
    qdrant.create_collection("labels", vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)})
    qdrant.upload_collection("labels", vectors={"dense": labels._vectors[picked]},
                             payload=[labels._rows[i] for i in picked], ids=[labels._rows[i]["chunk_id"] for i in picked])
    ours, theirs = (QdrantAdapter(client=c, collection_name="labels") for c in (labels, qdrant))
    question = (labels._vectors[picked[0]] + labels._vectors[picked[-1]]).tolist()
    for drug in DRUGS:
        calls = [
            lambda a: a.search(question, top_k=7, filters={"drug_name": drug}),
            lambda a: a.search(question, top_k=7, filters={"drug_name": drug, "canonical_section": ["warnings", "pregnancy"]}),
            lambda a: a.scroll_by_drug_sections(drug, ["warnings", "contraindications"], limit_per_section=2),
            lambda a: a.scroll_by_drug_all(drug, limit=12),
        ]
        for call in calls:
            found, expected = call(ours), call(theirs)
            assert found
            assert [(d.id, d.metadata) for d in found] == [(d.id, d.metadata) for d in expected]
            assert [d.score for d in found] == pytest.approx([d.score for d in expected], abs=0.001)


def test_callers_cannot_change_the_stored_labels(labels):
    adapter = QdrantAdapter(client=labels, collection_name="labels")
    adapter.scroll_by_drug_all("warfarin", limit=1)[0].metadata["content"] = "changed"
    assert adapter.scroll_by_drug_all("warfarin", limit=1)[0].metadata["content"] != "changed"


def test_unknown_drug_or_collection_finds_nothing(labels):
    adapter = QdrantAdapter(client=labels, collection_name="labels")
    assert adapter.scroll_by_drug_all("notadrug") == []
    assert adapter.search_collection("disease_guidelines", [0.1] * 384) == []


def test_common_drugs_are_included_without_made_up_product_names(labels):
    assert {"Digoxin", "Amiodarone", "Clopidogrel", "Warfarin", "Metformin"} <= set(labels._by_drug)
    headings = {row["content"].split(" | ")[0] for row in labels._rows}
    assert not [h for h in headings if re.search(r"-(Ds|Forte|Sr|Er)\b", h)]


def test_dashboard_shows_the_real_numbers(labels):
    from types import SimpleNamespace
    from app.api.router import get_corpus_stats, get_dashboard
    usecase = SimpleNamespace(vector_db=QdrantAdapter(client=labels, collection_name="labels"))
    assert get_dashboard(usecase)["total_drugs"] == get_corpus_stats(usecase)["drugs"] == len(labels._by_drug) > 400
    assert get_dashboard(usecase)["total_chunks"] == len(labels._rows)


@pytest.mark.parametrize("asked, stored", [
    ("piperacillin", "Piperacillin tazobactam"),
    ("sacubitril_valsartan", "Sacubitril valsartan"),
    ("amoxicillin_clavulanate", "Amoxicillin clavulanate"),
    ("amoxicillin", "Amoxicillin"),
])
def test_combination_drugs_are_found(labels, asked, stored):
    found = QdrantAdapter(client=labels, collection_name="labels").scroll_by_drug_all(asked)
    assert {d.metadata["drug_name"] for d in found} == {stored}
