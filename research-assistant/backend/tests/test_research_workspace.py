"""Research workspace features: overview, research matrix, gap explanations, literature check, proposal, export,
retry, and the race-safe entity insert that previously failed parallel ingestion."""
import subprocess, sys, tempfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db import Method, Paper, SessionLocal
from app.main import app
from app.services import extraction, literature_check

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client():
    with tempfile.TemporaryDirectory(prefix="ra-workspace-") as sample_dir, TestClient(app) as c:
        samples = Path(sample_dir)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_papers.py"), str(samples)], check=True)
        r = c.post("/auth/register", json={"name": "W", "email": "workspace@example.com", "password": "password123"})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        for pdf in sorted(samples.glob("paper_*.pdf")):
            assert c.post("/papers/upload", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}).status_code == 200
        yield c


@pytest.fixture(scope="module")
def gap_run(client):
    run = client.post("/research-gaps", json={"max_gaps": 15}).json()
    assert run["gaps"]
    return run


def test_overview_counts(client):
    o = client.get("/overview").json()
    assert o["papers"]["ready"] == o["papers"]["total"] > 0
    assert o["methods"] and o["datasets"] and o["years"]
    assert o["extraction"]["coverage"]["methods"] > 0


def test_gaps_have_plain_language_explanations(gap_run):
    for g in gap_run["gaps"]:
        assert g["headline"] and g["reasons"] and g["research_question"].strip()
    hit = next(g for g in gap_run["gaps"] if g["method"] == "Transformer" and g["dataset"] == "PC-GITA")
    assert hit["headline"].startswith("Transformer has not been tested on PC-GITA")
    assert any("explicitly mention" in r for r in hit["reasons"])


def test_latest_run_is_persisted(client, gap_run):
    latest = client.get("/research-gaps/latest").json()["run"]
    assert latest["run_id"] == gap_run["run_id"]
    assert [g["id"] for g in latest["gaps"]] == [g["id"] for g in gap_run["gaps"]]


def test_research_matrix_rows_and_coverage(client, gap_run):
    m = client.post("/research-matrix", json={}).json()
    assert len(m["rows"]) == len(gap_run["paper_ids"])
    assert {c["key"] for c in m["columns"]} >= {"problem", "methods", "datasets", "limitations", "future_work"}
    row = m["rows"][0]
    assert row["title"] and "chunk_ids" in row["datasets"]
    # every studied cell lists real papers; the planted gap is an open, gap-tagged cell
    cov = m["coverage"]
    for grid in [cov["overall"], *cov["by_problem"].values()]:
        for cell in grid["cells"]:
            assert (cell["status"] == "studied") == bool(cell["paper_ids"])
    cells = [c for grid in cov["by_problem"].values() for c in grid["cells"]
             if c["dataset"] == "PC-GITA" and c["method"] == "Transformer"]
    assert cells and all(c["status"] == "open" for c in cells)
    assert any(c.get("gap") for c in cells)


def _fake_openalex(count):
    def fake_get(url, **kwargs):
        works = [{"id": f"https://openalex.org/W{i}", "display_name": f"Work {i}", "publication_year": 2022,
                  "cited_by_count": 10 - i, "doi": None, "open_access": {}, "authorships": []} for i in range(min(count, 5))]
        return httpx.Response(200, json={"meta": {"count": count}, "results": works},
                              request=httpx.Request("GET", url))
    return fake_get


@pytest.mark.parametrize("count,verdict", [(0, "open"), (3, "sparse"), (240, "explored")])
def test_literature_check_verdicts(client, gap_run, monkeypatch, count, verdict):
    literature_check._CACHE.clear()
    monkeypatch.setattr(literature_check.httpx, "get", _fake_openalex(count))
    gap = next(g for g in gap_run["gaps"] if g["type"] == "combination")
    r = client.post(f"/research-gaps/{gap['id']}/check-literature")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == verdict and body["exact_count"] == count
    assert len(body["works"]) == min(count, 5)
    stored = client.get("/research-gaps/latest").json()["run"]
    assert next(g for g in stored["gaps"] if g["id"] == gap["id"])["literature_check"]["verdict"] == verdict


def test_literature_check_reports_network_failure(client, gap_run, monkeypatch):
    literature_check._CACHE.clear()

    def boom(*a, **k):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(literature_check.httpx, "get", boom)
    gap = gap_run["gaps"][0]
    assert client.post(f"/research-gaps/{gap['id']}/check-literature").status_code == 502


def test_query_quotes_multiword_terms_and_expands_synonyms():
    q = literature_check._query(["PC-GITA", "Some Unknown Method"])
    assert q == '"PC-GITA" AND "Some Unknown Method"'  # case/punctuation variants of PC-GITA collapse
    q = literature_check._query(["Transformer", "Italian Parkinson's Voice and Speech"])
    assert q.startswith("(Transformer OR ") and q.count(" AND ") == 1
    assert "\"Italian Parkinson's Voice and Speech\" OR " in q
    assert "," not in literature_check._query(["a, b", "c"])


def test_theme_without_specific_terms_is_not_keyword_checked(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("a broad theme must not be searched")
    monkeypatch.setattr(literature_check.httpx, "get", fail)
    r = literature_check.check_gap({"type": "evidence_cluster", "problem": "Parkinson's disease detection",
                                    "literature_query": ["CNN"]})
    assert r["verdict"] == "unchecked" and r["works"] == []


def test_theme_search_combines_specific_terms_with_the_field(monkeypatch):
    literature_check._CACHE.clear()
    seen = []

    def fake(url, **kwargs):
        seen.append(kwargs["params"]["filter"])
        return _fake_openalex(2)(url, **kwargs)
    monkeypatch.setattr(literature_check.httpx, "get", fake)
    r = literature_check.check_gap({"type": "evidence_cluster", "problem": "Parkinson's disease detection",
                                    "literature_query": ["CNN", "speaker-independent evaluation"]})
    assert r["verdict"] == "sparse"
    assert '"speaker-independent evaluation"' in seen[0] and "Parkinson's disease" in seen[0]


def test_proposal_is_grounded(client, gap_run):
    gap = next(g for g in gap_run["gaps"] if g["method"] == "Transformer" and g["dataset"] == "PC-GITA")
    p = client.post(f"/research-gaps/{gap['id']}/proposal").json()
    md = p["markdown"]
    for heading in ("## 1. Problem statement", "## 2. Research question", "## 4. Proposed methodology", "## References"):
        assert heading in md
    assert "Transformer" in md and "PC-GITA" in md
    assert p["references"] > 0 and "[P1]" in md


def test_bibtex_export(client):
    r = client.get("/export/bibtex")
    assert r.status_code == 200
    assert r.text.count("@article{") == len(client.get("/papers").json()["papers"])


def test_retry_failed_paper(client):
    papers = client.get("/papers").json()["papers"]
    target = papers[0]["id"]
    with SessionLocal() as db:
        p = db.get(Paper, target)
        p.status, p.error = "failed", "simulated failure"
        db.commit()
    r = client.post(f"/papers/{target}/retry")
    assert r.status_code == 200, r.text
    assert client.get(f"/papers/{target}").json()["status"] == "ready"


def test_get_or_create_survives_concurrent_insert():
    """Simulate another worker inserting the same method between our lookup and our insert."""
    name = "RaceMethod"
    with SessionLocal() as other:
        other.add(Method(name=name)); other.commit()
    with SessionLocal() as db:
        real_query = db.query
        calls = {"n": 0}

        class Miss:
            def filter_by(self, **kw):
                return self

            def first(self):
                return None

        def query(model, *args):
            calls["n"] += 1
            return Miss() if calls["n"] == 1 else real_query(model, *args)
        db.query = query
        obj = extraction._get_or_create(db, Method, name=name)
        db.query = real_query
        assert obj.id and obj.name == name
        assert db.query(Method).filter_by(name=name).count() == 1


def test_theme_search_concepts_are_short():
    from app.services.gaps import _concept
    assert _concept("speaker-independent model") == "speaker-independent"
    assert _concept("convolutional recurrent network") == "convolutional recurrent"
    assert _concept("CNN") == "CNN"


def test_unicode_hyphens_are_normalised():
    from app.services.llm import normalize_text
    assert normalize_text("speaker‑independent – CNN­RNN") == "speaker-independent - CNN-RNN"
    assert literature_check._phrase("speaker‑independent model") == '"speaker-independent model"'


def test_readable_problem_label():
    assert extraction.readable_problem_label(
        "Towards Automatic Assessment of Parkinson's Disease Medication State: a speech study") == \
        "Assessment of Parkinson's Disease Medication State"
    assert extraction.readable_problem_label("") == "General"
