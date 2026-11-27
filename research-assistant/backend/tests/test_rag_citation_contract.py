"""Ask contract: RAG composes the answer from source sentences; the LLM only explains it, and every explanation
claim must cite and be verified against the passages. Quota limits fail fast instead of making the user wait."""
import time

import pytest

from app.config import settings
from app.services import llm as llm_module
from app.services import rag

TEXT = "The study used speech recordings and support vector machines to classify Parkinson disease."


def setup_rag(monkeypatch, replies, text=TEXT, llm_on=True):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key" if llm_on else "")
    monkeypatch.setattr(rag.llm, "provider", "groq")
    monkeypatch.setattr(rag, "owned_ready_ids", lambda *args: [11])
    monkeypatch.setattr(rag, "retrieve", lambda *args: [{
        "chunk_id": 42, "paper_id": 11, "paper_title": "Speech study", "page": 2,
        "section": "method", "text": text, "score": 1.0, "rerank_score": 1.0}])
    monkeypatch.setattr(rag, "_supported", lambda *args: True)
    calls = []
    remaining = iter(replies)

    def complete(system, prompt, max_tokens):
        calls.append(prompt)
        reply = next(remaining)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(rag.llm, "complete", complete)

    class Verifier:
        def complete_json(self, *args):
            return {"verdicts": [{"id": 0, "supported": False, "supports": []}]}
    monkeypatch.setattr(rag, "get_verifier", lambda: Verifier())
    return calls


def test_answer_comes_from_source_sentences_without_any_llm(monkeypatch):
    calls = setup_rag(monkeypatch, [], llm_on=False)
    result = rag.answer_question(None, 1, "What speech models were used?")
    assert calls == []
    assert result["mode"] == "rag" and TEXT.rstrip(".") in result["answer"]
    assert all(c["verified"] for c in result["claims"])
    assert result["claims"][0]["supporting_quotes"][0]["text"] == TEXT
    assert result["citations"][0]["chunk_id"] == 42
    assert result["explanation"]["status"] == "off"


def test_explanation_with_valid_citations_uses_one_call(monkeypatch):
    calls = setup_rag(monkeypatch, ["- " + TEXT + " [1]"])
    result = rag.answer_question(None, 1, "What speech models were used?")
    assert len(calls) == 1 and "ANSWER FROM THE PASSAGES" in calls[0]
    assert result["explanation"]["status"] == "verified"
    assert result["explanation"]["claims"][0]["markers"] == [1]


@pytest.mark.parametrize("first", [TEXT, TEXT + " [99]."])
def test_explanation_with_missing_or_invalid_citations_gets_one_repair(monkeypatch, first):
    calls = setup_rag(monkeypatch, [first, TEXT + " [1]."])
    result = rag.answer_question(None, 1, "What speech models were used?")
    assert len(calls) == 2 and "missing or invalid citation" in calls[1]
    assert result["explanation"]["status"] == "verified"


def test_failed_repair_hides_explanation_but_keeps_answer(monkeypatch):
    setup_rag(monkeypatch, [TEXT, TEXT + " [0]."])
    result = rag.answer_question(None, 1, "What speech models were used?")
    assert result["explanation"]["status"] == "failed" and not result["explanation"]["claims"]
    assert TEXT.rstrip(".") in result["answer"] and result["citations"][0]["chunk_id"] == 42


def test_unsupported_explanation_claim_is_withheld(monkeypatch):
    unsupported = "Quantum particles cure Parkinson disease [1]."
    setup_rag(monkeypatch, [f"- {TEXT} [1]\n- {unsupported}"])
    result = rag.answer_question(None, 1, "What speech models were used?")
    exp = result["explanation"]
    assert exp["status"] == "partly_verified"
    assert all("Quantum" not in c["text"] for c in exp["claims"])
    assert "Quantum" in exp["withheld_claims"][0]["text"] and "withheld" in exp["notice"]


def test_quota_exhausted_returns_answer_with_a_notice(monkeypatch):
    setup_rag(monkeypatch, [llm_module.LLMUnavailable("Every configured model has reached its usage limit")])
    result = rag.answer_question(None, 1, "What speech models were used?")
    assert result["explanation"]["status"] == "unavailable" and "usage limit" in result["explanation"]["notice"]
    assert TEXT.rstrip(".") in result["answer"]


def test_paper_reference_markers_are_not_answer_citations(monkeypatch):
    text = "Prior work used support vector machines for Parkinson speech detection [12]."
    setup_rag(monkeypatch, [], text=text, llm_on=False)
    result = rag.answer_question(None, 1, "Which speech detection models were used for Parkinson?")
    assert "(ref. 12)" in result["answer"] and "[12]" not in result["answer"]
    assert result["claims"][0]["supporting_quotes"][0]["text"] == text


def test_specific_sentences_beat_general_ones_and_captions_are_skipped(monkeypatch):
    text = ("(B) Distribution of the best accuracy of model types reported by reviewed studies. "
            "While we focus on the most widely used datasets, further details on other datasets are provided elsewhere. "
            "The SVM reached 91.3% accuracy on the PC-GITA dataset.")
    setup_rag(monkeypatch, [], text=text, llm_on=False)
    result = rag.answer_question(None, 1, "Which datasets were used and what accuracy was reported?")
    texts = [c["text"] for c in result["claims"]]  # shown in reading order, not rank order
    assert any(t.startswith("The SVM reached 91.3% accuracy on the PC-GITA dataset") for t in texts)
    assert all(not t.startswith("(B)") for t in texts)
    q = "Which datasets were used and what accuracy was reported?"
    assert rag._specificity_bonus(q, "The SVM reached 91.3% accuracy on the PC-GITA dataset.") > \
        rag._specificity_bonus(q, "While we focus on the most widely used datasets, details are elsewhere.")


def test_daily_limit_fails_fast_and_tries_the_other_model(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_MODEL", "model-a")
    monkeypatch.setattr(settings, "LLM_VERIFIER_MODEL", "model-b")
    monkeypatch.setattr(settings, "LLM_FALLBACK_MODELS", "")
    llm_module._EXHAUSTED.clear()
    seen = []

    def handler(request):
        import json
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "model-a":
            return llm_module.httpx.Response(429, headers={"retry-after": "577"}, json={"error": {
                "message": "Rate limit reached for model on tokens per day (TPD): Limit 200000, Used 198538"}})
        return llm_module.httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
    transport = llm_module.httpx.MockTransport(handler)
    real_client = llm_module.httpx.Client
    monkeypatch.setattr(llm_module.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    client = llm_module.LLMClient()
    started = time.time()
    assert client.complete("s", "u") == "ok"
    assert seen == ["model-a", "model-b"] and time.time() - started < 5
    assert client.complete("s", "u") == "ok" and seen[-1] == "model-b"  # model-a is skipped while exhausted
    llm_module._EXHAUSTED.clear()


def test_all_models_exhausted_raises_llm_unavailable_quickly(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(settings, "LLM_MODEL", "model-a")
    monkeypatch.setattr(settings, "LLM_VERIFIER_MODEL", "")
    llm_module._EXHAUSTED.clear()
    transport = llm_module.httpx.MockTransport(lambda request: llm_module.httpx.Response(
        429, headers={"retry-after": "600"}, json={"error": {"message": "tokens per day (TPD)"}}))
    real_client = llm_module.httpx.Client
    monkeypatch.setattr(llm_module.httpx, "Client", lambda **kw: real_client(transport=transport, **kw))
    started = time.time()
    with pytest.raises(llm_module.LLMUnavailable) as err:
        llm_module.LLMClient().complete("s", "u")
    assert time.time() - started < 5 and "available again in about 10 min" in str(err.value)
    llm_module._EXHAUSTED.clear()
