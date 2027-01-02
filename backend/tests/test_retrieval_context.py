"""What the model is given for a question, using a small in-memory database."""
import re
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.domain.models import MedicalQuery
from app.infrastructure.vector_db import QdrantAdapter
from app.usecases.rag_usecase import ProcessClinicalQueryUseCase, _fit_to_budget, _names_drug

LONG = " Further text about the patient." * 32  # long enough that not everything fits
SECTIONS = ["drug_interactions", "cyp_interactions", "coadministration", "warnings_and_precautions", "boxed_warning",
            "contraindications", "warnings", "precautions", "dosage_and_administration", "renal_dose", "dose_adjustment",
            "administration", "monitoring", "adverse_reactions", "indications", "mechanism_of_action",
            "clinical_pharmacology", "pregnancy", "renal_impairment"]
DRUGS = ["Pantoprazole", "Lansoprazole", "Insulin aspart"]


class FakeEmbedding:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_sparse(self, text):
        return {}


@pytest.fixture
def usecase():
    client = QdrantClient(":memory:")
    client.create_collection("openfda_labels", vectors_config={"dense": VectorParams(size=2, distance=Distance.COSINE)})
    client.upsert("openfda_labels", [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_DNS, drug + section)),
            vector={"dense": [1.0, 0.01 * i]},
            payload={"content": f"Drug: {drug} | Section: {section} | {drug} {section} facts.{LONG}", "source": "DailyMed",
                     "drug_name": drug, "section": section, "canonical_section": section, "authority": "DailyMed"},
        )
        for drug in DRUGS for i, section in enumerate(SECTIONS)
    ])
    return ProcessClinicalQueryUseCase(None, QdrantAdapter(client=client), FakeEmbedding(), None)


def given(usecase, question):
    return usecase._build_context(MedicalQuery(question=question))[0]


def test_patient_group_section_reaches_the_model_and_cards_stay_filled(usecase):
    context = given(usecase, "Is pantoprazole safe during pregnancy?")
    assert "Pantoprazole pregnancy facts" in context
    for card in ("Clinical Overview", "Dosing & Administration", "Contraindications & Safety", "Co-Administration Risks"):
        assert f"--- Category: {card} ---" in context


def test_two_word_drug_is_found(usecase):
    assert "Insulin aspart pregnancy facts" in given(usecase, "Is insulin aspart safe during pregnancy?")


def test_other_drugs_label_is_never_given(usecase):
    context = given(usecase, "Can I use pantoprazole in a patient with renal impairment?")
    assert "Pantoprazole renal_impairment facts" in context
    assert not re.search("Lansoprazole|Insulin", context)


def test_answer_survives_a_failed_best_match_search(usecase, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("search is down")

    monkeypatch.setattr(usecase.vector_db, "search", fail)
    assert "--- Category: Contraindications & Safety ---" in given(usecase, "Who should not take pantoprazole?")


def test_patient_mode_gives_as_many_label_passages_as_normal_mode(usecase):
    # Patient mode also retrieves passages it cannot show; they must not use up the space
    question = "Is pantoprazole safe during pregnancy?"
    patient = usecase._build_context(MedicalQuery(question=question, mode="PATIENT_SCENARIO"))[0]
    assert patient.count("Section: ") == given(usecase, question).count("Section: ")


def test_prompt_says_where_patient_group_advice_goes(usecase):
    prompt = usecase._build_prompt(given(usecase, "Is pantoprazole safe during pregnancy?"), "Is pantoprazole safe during pregnancy?")
    assert "--- Category: Special Populations ---" in prompt
    assert 'put facts from "Special Populations" documents under "Warnings"' in prompt


def test_drug_names_match_whole_words_only():
    assert _names_drug("what is hydrochlorothiazide used for?", "hydrochlorothiazide")
    assert not _names_drug("what is hydrochlorothiazide used for?", "chlorothiazide")


def test_two_drug_question_keeps_the_section_it_asks_about(usecase):
    context = given(usecase, "Can pantoprazole or lansoprazole be taken during pregnancy?")
    assert "Pantoprazole pregnancy facts" in context
    assert "Lansoprazole pregnancy facts" in context


def test_drug_added_by_the_rule_engine_keeps_its_passages(usecase, monkeypatch):
    from app.usecases.clinical_rule_engine import ClinicalRuleEngine

    monkeypatch.setattr(ClinicalRuleEngine, "evaluate_patient_medications", lambda *a, **k: {"decisions": {"lansoprazole": {}}})
    assert "Drug: Lansoprazole" in given(usecase, "Is pantoprazole safe during pregnancy?")


def test_failed_drug_filter_never_returns_other_drugs(usecase, monkeypatch):
    real = usecase.vector_db.client.query_points

    def only_without_filter(**kwargs):
        if kwargs.get("query_filter"):
            raise RuntimeError("400 Index required")
        return real(**kwargs)

    monkeypatch.setattr(usecase.vector_db.client, "query_points", only_without_filter)
    assert usecase.vector_db.search([1.0, 0.0], filters={"drug_name": "pantoprazole"}) == []


@pytest.mark.parametrize("question", ["What is the usual dose of digoxin?", "What is the usual dose of zzqxamab?"])
def test_drug_we_hold_no_label_for_gets_no_passages(usecase, question):
    assert "DOCUMENT" not in given(usecase, question)


def test_blank_sections_take_no_room(usecase):
    docs = usecase.vector_db.scroll_by_drug_sections("pantoprazole", ["pregnancy", "warnings"])
    blank, useful = docs[0], docs[1]
    blank.content = "Drug: Pantoprazole | Section: pregnancy | No information provided." + LONG
    assert _fit_to_budget([blank, useful], {"card": [blank, useful]}, ["card"], len(useful.content) + 150) == {useful.id}
