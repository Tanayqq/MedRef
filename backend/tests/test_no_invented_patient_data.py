"""MedRef may only use patient details the question gives, and never calls a drug safe on its own."""
from types import SimpleNamespace

import groq
import httpx
import pytest

from app.citation_map import CitationMap
from app.domain.models import MedicalQuery
from app.infrastructure.llm_providers import GroqProvider
from app.usecases.clinical_rule_engine import ClinicalRuleEngine
from tests.test_retrieval_context import usecase  # noqa: F401 (fixture)

AI_ANSWER = "### Metformin\n#### Warnings\nLactic acidosis has been reported.[1]"


def rules(question, *drugs):
    return ClinicalRuleEngine.evaluate_patient_medications(question, list(drugs))


def shown(usecase, question, *drugs, answer=AI_ANSWER):
    sources = CitationMap()
    sources.add_entry(uuid="1", citation_number="1", source="DailyMed", drug="Metformin", section="Warnings", text="Lactic acidosis. Contraindicated with eGFR below 30.")
    sources.add_entry(uuid="2", citation_number="2", source="DailyMed", drug="Digoxin", section="Drug Interactions", text="Amiodarone increases digoxin concentration.")
    return usecase._post_process_and_validate(answer, [], sources, question_text=question, rule_decisions=rules(question, *drugs))[0]


@pytest.mark.parametrize("question, drug", [
    ("Can metformin be used in patients with kidney problems?", "metformin"),
    ("Is pantoprazole safe for patients with liver disease?", "pantoprazole"),
    ("Can a patient take ibuprofen with warfarin?", "ibuprofen"),
])
def test_question_without_lab_values_gets_the_ai_answer_only(usecase, question, drug):
    found = rules(question, drug)
    assert found["labs"] == {}
    assert {d["action"] for d in found["decisions"].values()} == {"NOT CHECKED"}
    answer = shown(usecase, question, drug)
    assert answer.startswith("### Metformin") and "K+" not in answer


@pytest.mark.parametrize("question", [
    "Patient at week 6 of pregnancy on metformin", "Patient on warfarin given vitamin K 10 mg",
    "Patient takes potassium 20 mEq tablets", "Patient with CKD stage 4, stroke risk 3",
])
def test_other_numbers_are_not_read_as_lab_values(question):
    assert rules(question)["labs"] == {}


@pytest.mark.parametrize("question, labs", [
    ("potassium level is 6.2 and eGFR of 25", {"potassium": 6.2, "egfr": 25.0}),
    ("K+ 5.6 mEq/L, eGFR: 48", {"potassium": 5.6, "egfr": 48.0}),
    ("eGFR (CKD-EPI) = 22, serum potassium (fasting) 4.9.", {"potassium": 4.9, "egfr": 22.0}),
])
def test_given_lab_values_are_read(question, labs):
    assert rules(question)["labs"] == labs


def test_real_hazards_are_shown_once_above_the_ai_answer(usecase):
    answer = shown(usecase, "Patient with eGFR 25 and potassium 6.2 on metformin, spironolactone and metoprolol", "metformin", "spironolactone", "metoprolol")
    assert "| Metformin XR | STOP |" in answer
    assert "| Spironolactone | HOLD |" in answer
    assert "| Metoprolol Succinate | NOT CHECKED |" in answer
    assert "Severe Hyperkalemia" in answer
    assert answer.count("1. Immediate Life-Threatening Problems") == 1
    assert answer.index("STOP") < answer.index("Lactic acidosis has been reported.")


def test_missing_lab_value_is_said_to_be_missing(usecase):
    answer = shown(usecase, "Patient on digoxin and amiodarone", "digoxin", "amiodarone")
    assert "| Digoxin | REDUCE DOSE |" in answer
    assert "potassium was not checked" in answer and "kidney dosing was not checked" in answer
    assert "4.2" not in answer and "GDMT" not in answer


def test_rules_never_clear_a_drug_or_quote_a_missing_value():
    drugs = ["vancomycin", "zosyn", "enalapril", "ibuprofen", "furosemide", "allopurinol", "apixaban", "sertraline", "linezolid", "somedrug"]
    found = str(rules("Patient with potassium 5.7", *drugs))
    assert "CONTINUE" not in found and "nan" not in found
    assert "Ibuprofen ↔ Enalapril ↔ Furosemide" in found and "Linezolid ↔ Sertraline" in found
    assert "severe AKI/CKD" not in found and "Renal impairment" not in found


def test_ai_is_told_not_to_assume_a_verdict(usecase):
    question = "Patient on pantoprazole"
    prompt = usecase._build_prompt("", question, mode="PATIENT_SCENARIO", rule_decisions=rules(question, "pantoprazole"))
    assert "NOT ENOUGH INFORMATION" in prompt
    assert "Action = " not in prompt and "Class 1A GDMT" not in prompt and "None identified in context.\n\n### 4" not in prompt


def test_each_fact_keeps_the_name_of_its_drug(usecase):
    answer = shown(usecase, "warfarin and ibuprofen", answer="### Warfarin\n#### Dosing\nNot found in available sources.\n#### Warnings\nBleeding.\n"
                                                             "### Ibuprofen\n#### Warnings\nStomach ulcers.\n### Aspirin\n#### Warnings\nNot found in available sources.")
    assert answer == "### Warfarin\n#### Warnings\nBleeding.\n### Ibuprofen\n#### Warnings\nStomach ulcers."


def test_ai_writes_no_second_report_under_the_rule_report(usecase):
    question = "Patient with eGFR 25 on metformin"
    prompt = usecase._build_prompt("", question, mode="PATIENT_SCENARIO", rule_decisions=rules(question, "metformin"))
    assert "Medication-by-Medication Review" not in prompt and "CITATIONS ARE MANDATORY" in prompt


def groq_with(reply):
    provider, tried = GroqProvider(api_key="test"), []

    def create(model, **kwargs):
        tried.append(model)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply(model)))])

    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return provider, tried


def test_next_model_answers_when_the_first_is_busy_or_silent(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def busy(model):
        if model.endswith("120b"):
            response = httpx.Response(429, headers={"retry-after": "40"}, request=httpx.Request("POST", "https://test"))
            raise groq.RateLimitError("busy", response=response, body=None)
        return "Avoid.【2†source】"

    provider, tried = groq_with(busy)
    assert provider.generate("question") == "Avoid.[2]"
    assert tried == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

    with pytest.raises(RuntimeError, match="No AI model answered"):
        groq_with(lambda model: "")[0].generate("question")


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def generate(self, prompt):
        reply = self.replies.pop(0) if self.replies else None
        if reply is None:
            raise RuntimeError("down")
        return reply


def test_failed_ai_says_so_and_a_failed_retry_keeps_the_first_answer(usecase):
    question = MedicalQuery(question="What are the warnings of pantoprazole?")
    usecase.llm = FakeLLM()
    failed = usecase.execute(question).answer
    assert "No AI answer" in failed and "validated" not in failed
    usecase.llm = FakeLLM("### Pantoprazole\n#### Warnings\nThis sentence has no citation.")
    assert "This sentence has no citation." in usecase.execute(question).answer
