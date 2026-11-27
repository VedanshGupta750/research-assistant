"""Research matrices a researcher can read directly.

* Literature matrix: one row per paper, one column per research dimension (the synthesis matrix used in
  systematic reviews). Every cell keeps pointers to the passages it came from.
* Coverage map: for each research problem, a dataset x method grid whose cells list the actual papers. Empty cells
  whose dataset and method are both in use nearby are marked "open" — the structural signal the gap detector scores.
* Overview: corpus-level counts for the dashboard.
"""
from collections import Counter, defaultdict
from itertools import product

from sqlalchemy.orm import Session

from ..db import (Author, Dataset, GapRun, Method, Paper, PaperAuthor, PaperDataset, PaperMethod, PaperProblem,
                  Problem)
from .extraction import get_fields
from .llm import llm

MATRIX_EXCLUDED_CATEGORIES = {"feature", "technique"}

LIT_COLUMNS = [
    {"key": "problem", "label": "Research problem"},
    {"key": "objective", "label": "Objective"},
    {"key": "approach", "label": "Proposed approach"},
    {"key": "methods", "label": "Methods & baselines"},
    {"key": "datasets", "label": "Datasets"},
    {"key": "metrics", "label": "Metrics"},
    {"key": "best_result", "label": "Best reported result"},
    {"key": "contributions", "label": "Key contributions"},
    {"key": "limitations", "label": "Limitations"},
    {"key": "future_work", "label": "Future work"},
]


def _cell(text, chunk_ids=None, items=None):
    ids = list(dict.fromkeys(c for c in (chunk_ids or []) if c))
    return {"text": text or "", "chunk_ids": ids, "items": items or []}


def _authors(db: Session, paper_id: int) -> list[str]:
    return [a.name for a in db.query(Author).join(PaperAuthor, PaperAuthor.author_id == Author.id)
            .filter(PaperAuthor.paper_id == paper_id).order_by(PaperAuthor.author_order)]


def literature_row(db: Session, p: Paper) -> dict:
    f = get_fields(db, p.id)
    v = lambda k: f.get(k, {}).get("value")  # noqa: E731
    methods = [m for m in v("methods") or [] if m.get("category") not in MATRIX_EXCLUDED_CATEGORIES]
    proposed = [m for m in methods if m.get("role") == "proposed"]
    others = [m for m in methods if m.get("role") != "proposed"]
    objectives = v("objectives") or []
    problem = v("research_problem") or {}
    records = sorted(v("result_records") or [], key=lambda r: -r["value"])
    best = records[0] if records else None
    best_text = ""
    if best:
        context = " on ".join(str(best[k]) for k in ("method", "dataset") if best.get(k))
        best_text = f"{best['value']}% {best['metric']}" + (f" ({context})" if context else "")
    lst = lambda k, n=3: (v(k) or [])[:n]  # noqa: E731
    problems = [x["name"] for x in v("problems") or []]
    return {
        "paper_id": p.id, "title": p.title or p.filename, "year": p.year, "venue": p.venue,
        "authors": _authors(db, p.id), "citation_count": p.citation_count, "problem_labels": problems,
        "problem": _cell(problem.get("text") or ", ".join(problems), [problem.get("chunk_id")]),
        "objective": _cell(objectives[0]["text"] if objectives else "", [o.get("chunk_id") for o in objectives[:1]]),
        "approach": _cell(", ".join(m["name"] for m in proposed), [m.get("chunk_id") for m in proposed],
                          [m["name"] for m in proposed]),
        "methods": _cell(", ".join(m["name"] for m in others), [m.get("chunk_id") for m in others],
                         [m["name"] for m in others]),
        "datasets": _cell(", ".join(d["name"] for d in v("datasets") or []),
                          [d.get("chunk_id") for d in v("datasets") or []], [d["name"] for d in v("datasets") or []]),
        "metrics": _cell(", ".join(m["name"] for m in v("metrics") or []),
                         [m.get("chunk_id") for m in v("metrics") or []], [m["name"] for m in v("metrics") or []]),
        "best_result": _cell(best_text, [best["chunk_id"]] if best else []),
        "contributions": _cell(" ".join(x["text"] for x in lst("contributions", 2)),
                               [x.get("chunk_id") for x in lst("contributions", 2)]),
        "limitations": _cell(" ".join(x["text"] for x in lst("limitations")),
                             [x.get("chunk_id") for x in lst("limitations")], [x["text"] for x in lst("limitations")]),
        "future_work": _cell(" ".join(x["text"] for x in lst("future_work")),
                             [x.get("chunk_id") for x in lst("future_work")], [x["text"] for x in lst("future_work")]),
    }


def load_entity_sets(db: Session, pid_list: list[int]):
    prob = {r.id: r.name for r in db.query(Problem).all()}
    ds = {r.id: r.name for r in db.query(Dataset).all()}
    ms = {r.id: (r.name, r.category) for r in db.query(Method).all()}
    P_of, D_of, M_of = defaultdict(set), defaultdict(set), defaultdict(set)
    for r in db.query(PaperProblem).filter(PaperProblem.paper_id.in_(pid_list)):
        P_of[r.paper_id].add(prob[r.problem_id])
    for r in db.query(PaperDataset).filter(PaperDataset.paper_id.in_(pid_list)):
        D_of[r.paper_id].add(ds[r.dataset_id])
    for r in db.query(PaperMethod).filter(PaperMethod.paper_id.in_(pid_list)):
        name, category = ms[r.method_id]
        if category not in MATRIX_EXCLUDED_CATEGORIES:
            M_of[r.paper_id].add(name)
    return P_of, D_of, M_of


def coverage_from_sets(papers: list[Paper], P_of, D_of, M_of, gaps: list[dict] | None = None) -> dict:
    """Dataset x method grids (overall, and per research problem) whose cells list the papers in them.

    Cell status:
      studied  - at least one paper uses this dataset with this method
      open     - no paper does, but the dataset and the method are each used by others in this scope
      thin     - no paper does, and the dataset or method is barely used, so the hole says little
    A cell is also tagged with the gap id when the detector ranked it as a candidate.
    """
    gap_cells = {}
    for g in gaps or []:
        if g.get("type") == "combination" and g.get("id"):
            gap_cells[(g["problem"], g["dataset"], g["method"])] = {"id": g["id"], "score": g["score"],
                                                                    "headline": g.get("headline")}
    corpus_size = len(papers)
    min_support = 2 if corpus_size >= 10 else 1
    # Same rule as the gap detector: a method counts as available if anyone in the library uses it, so a method
    # proven on another problem can still make an empty cell here meaningful (a transfer opportunity).
    library_methods = Counter(m for p in papers for m in M_of[p.id])

    def grid(pids: list[int], problem: str | None) -> dict:
        D, M = Counter(), Counter()
        cells = defaultdict(list)
        for pid in pids:
            for d in D_of[pid]:
                D[d] += 1
            for m in M_of[pid]:
                M[m] += 1
            for d, m in product(sorted(D_of[pid]), sorted(M_of[pid])):
                cells[(d, m)].append(pid)
        datasets = [d for d, _ in sorted(D.items(), key=lambda x: (-x[1], x[0]))]
        methods = [m for m, _ in sorted(M.items(), key=lambda x: (-x[1], x[0]))]
        out_cells, open_count = [], 0
        for d in datasets:
            for m in methods:
                ids = cells.get((d, m), [])
                if ids:
                    status = "studied"
                elif D[d] >= min_support and library_methods[m] >= min_support and (D[d] + library_methods[m]) >= 3:
                    status = "open"; open_count += 1
                else:
                    status = "thin"
                cell = {"dataset": d, "method": m, "paper_ids": ids, "status": status}
                gap = None
                if problem:
                    gap = gap_cells.get((problem, d, m))
                else:
                    gap = next((v for (gp, gd, gm), v in gap_cells.items() if gd == d and gm == m), None)
                if gap:
                    cell["gap"] = gap
                out_cells.append(cell)
        total = len(datasets) * len(methods)
        studied = sum(1 for c in out_cells if c["status"] == "studied")
        return {"problem": problem, "paper_ids": pids, "datasets": datasets, "methods": methods,
                "dataset_counts": dict(D), "method_counts": dict(M), "cells": out_cells,
                "summary": {"cells": total, "studied": studied, "open": open_count,
                            "thin": total - studied - open_count}}

    pid_list = [p.id for p in papers]
    by_problem = defaultdict(list)
    for pid in pid_list:
        for prob in P_of[pid]:
            by_problem[prob].append(pid)
    problems = sorted(by_problem, key=lambda p: (-len(by_problem[p]), p))
    return {"papers": [{"paper_id": p.id, "title": p.title or p.filename, "year": p.year} for p in papers],
            "overall": grid(pid_list, None),
            "problems": [{"name": p, "paper_count": len(by_problem[p])} for p in problems],
            "by_problem": {p: grid(by_problem[p], p) for p in problems},
            "missing": {"no_dataset": [i for i in pid_list if not D_of[i]],
                        "no_method": [i for i in pid_list if not M_of[i]]},
            "min_support": min_support}


def research_matrix(db: Session, user_id: int, paper_ids: list[int] | None) -> dict:
    q = db.query(Paper).filter(Paper.upload_user_id == user_id, Paper.status == "ready")
    if paper_ids:
        q = q.filter(Paper.id.in_(paper_ids))
    papers = q.order_by(Paper.year.desc().nullslast(), Paper.id).all()
    pids = [p.id for p in papers]
    P_of, D_of, M_of = load_entity_sets(db, pids)
    latest = latest_run(db, user_id)
    gaps = latest["gaps"] if latest and set(latest.get("paper_ids") or []) >= set(pids) else []
    return {"columns": LIT_COLUMNS, "rows": [literature_row(db, p) for p in papers],
            "coverage": coverage_from_sets(papers, P_of, D_of, M_of, gaps),
            "gap_run_id": latest["run_id"] if gaps else None}


def latest_run(db: Session, user_id: int) -> dict | None:
    import json
    row = db.query(GapRun).filter(GapRun.user_id == user_id).order_by(GapRun.id.desc()).first()
    return json.loads(row.payload) if row else None


def overview(db: Session, user_id: int) -> dict:
    papers = db.query(Paper).filter(Paper.upload_user_id == user_id).all()
    ready = [p for p in papers if p.status == "ready"]
    pids = [p.id for p in ready]
    P_of, D_of, M_of = load_entity_sets(db, pids)
    status = Counter(p.status for p in papers)
    years = Counter(p.year for p in ready if p.year)
    count = lambda sets: [{"name": k, "count": v} for k, v in  # noqa: E731
                          sorted(Counter(x for s in sets.values() for x in s).items(), key=lambda x: (-x[1], x[0]))]
    fields_present = Counter()
    for pid in pids:
        f = get_fields(db, pid)
        for key in ("research_problem", "methods", "datasets", "result_records", "limitations", "future_work",
                    "contributions"):
            if f.get(key, {}).get("value"):
                fields_present[key] += 1
    run = latest_run(db, user_id)
    gap_summary = None
    if run:
        gap_summary = {"run_id": run["run_id"], "count": len(run["gaps"]), "corpus_size": run["corpus_size"],
                       "top": [{"id": g.get("id"), "headline": g.get("headline") or g["description"],
                                "score": g["score"], "tier": g["tier"],
                                "verdict": (g.get("literature_check") or {}).get("verdict")} for g in run["gaps"][:3]]}
    return {"papers": {"total": len(papers), "ready": len(ready), "processing": status.get("processing", 0),
                       "failed": status.get("failed", 0), "metadata_only": status.get("metadata_only", 0)},
            "failed_papers": [{"id": p.id, "title": p.title or p.filename, "error": (p.error or "")[:200]}
                              for p in papers if p.status == "failed"],
            "years": [{"year": y, "count": years[y]} for y in sorted(years)],
            "problems": count(P_of), "methods": count(M_of), "datasets": count(D_of),
            "extraction": {"llm": llm.provider if llm.available else None,
                           "coverage": {k: fields_present[k] for k in ("research_problem", "methods", "datasets",
                                                                      "result_records", "limitations", "future_work",
                                                                      "contributions")},
                           "ready": len(ready)},
            "latest_gaps": gap_summary}
