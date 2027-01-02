"""Does the right label section reach the AI? 96 questions, written before the search was fixed and not used while fixing it.

Run from backend/: python evaluation/label_search.py
Uses the label data that ships with the app. No AI service or key is needed.
The result is shown on the website's dashboard (frontend/src/components/Dashboard.tsx).
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import structlog

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))

from app.api.dependencies import get_embedding_model
from app.domain.models import MedicalQuery
from app.infrastructure.vector_db import BuiltInLabels, QdrantAdapter
from app.usecases.rag_usecase import ProcessClinicalQueryUseCase

questions = json.loads(Path(__file__).with_name("label_search_questions.json").read_text(encoding="utf-8"))
labels = QdrantAdapter(client=BuiltInLabels("openfda_labels"))  # never a Qdrant server that happens to be running
usecase = ProcessClinicalQueryUseCase(None, labels, get_embedding_model(), None)
missed, found = [], 0
for item in questions:
    sent_to_ai, sources = usecase._build_context(MedicalQuery(question=item["query"]))[:2]
    right = [c for c in sources if (c.drug or "").lower() == item["expected_drug"].lower() and c.section == item["expected_section"]]
    found += bool(right)
    # A source can be found and still be left out of the text, which has a size limit
    if not any(f"DOCUMENT {c.document_id}\n" in sent_to_ai for c in right):
        missed.append(item)

for item in missed:
    print(f"missed: {item['expected_drug']} / {item['expected_section']}: {item['query']}")
print(f"The right label section was found for {found} of {len(questions)} questions, and was in the text sent to the AI for {len(questions) - len(missed)}.")
