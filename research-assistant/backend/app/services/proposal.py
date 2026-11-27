"""Turn a candidate gap into a research-proposal outline.

Deterministic and grounded: every statement comes from the gap payload, the extracted paper fields, or the
wider-literature check. Paper tags [P1].. map to the reference list, like the literature review.
"""
from collections import Counter

from sqlalchemy.orm import Session

from ..db import Paper
from .extraction import is_public
from .matrix import literature_row, load_entity_sets


def _tag(order: dict, pid: int) -> str:
    if pid not in order:
        order[pid] = len(order) + 1
    return f"[P{order[pid]}]"


def build(db: Session, user_id: int, gap: dict, run: dict) -> dict:
    pids = [i for i in run.get("paper_ids") or []]
    papers = {p.id: p for p in db.query(Paper).filter(Paper.upload_user_id == user_id, Paper.id.in_(pids)).all()}
    P_of, D_of, M_of = load_entity_sets(db, list(papers))
    rows = {pid: literature_row(db, p) for pid, p in papers.items()}
    order: dict[int, int] = {}
    problem, dataset, method = gap.get("problem"), gap.get("dataset"), gap.get("method")

    # Papers that define the context of this gap
    if gap["type"] == "combination":
        on_dataset = [i for i in papers if dataset in D_of[i] and (not P_of[i] or problem in P_of[i])]
        with_method = [i for i in papers if method in M_of[i] and i not in on_dataset]
        context_ids = on_dataset + with_method
    else:
        ev_ids = [e["paper_id"] for e in gap.get("evidence", []) if e.get("paper_id")]
        context_ids = list(dict.fromkeys(ev_ids)) or [i for i in papers if problem in P_of[i]]
        on_dataset, with_method = context_ids, []
    context_ids = [i for i in dict.fromkeys(context_ids) if i in papers][:8]

    metrics = Counter(m for i in (on_dataset or context_ids) for m in rows[i]["metrics"]["items"])
    metric_list = [m for m, _ in metrics.most_common(3)] or ["Accuracy", "F1"]
    baselines = [m for m, _ in Counter(m for i in on_dataset for m in M_of[i] if m != method).most_common(3)]
    check = gap.get("literature_check") or {}

    md = [f"# Research proposal: {gap.get('headline') or gap['description']}", ""]
    md += ["*Draft generated from your library. Every claim is tagged with the paper it comes from; check them "
           "before reuse.*", ""]

    md += ["## 1. Problem statement", ""]
    md += [f"- {r}" for r in gap.get("reasons", [])] + [""]

    md += ["## 2. Research question and hypothesis", "", f"**Research question.** {gap['research_question']}", ""]
    if gap["type"] == "combination":
        base = ", ".join(baselines) if baselines else "the methods currently reported on this dataset"
        md += [f"**Hypothesis (H1).** {method} achieves better {metric_list[0]} than {base} for {problem} on {dataset}.",
               f"**Null hypothesis (H0).** {method} performs no better than {base} on {dataset}.", ""]
    elif gap["type"] == "contradiction":
        md += ["**Hypothesis (H1).** The reported difference is explained by evaluation protocol (data split, speaker "
               "independence, preprocessing) rather than by the method itself.", ""]
    else:
        md += ["**Hypothesis (H1).** Addressing the issue raised repeatedly in these papers measurably improves "
               f"results for {problem}.", ""]

    md += ["## 3. Background from your library", ""]
    if not context_ids:
        md += ["No closely related papers were found in the analysed corpus.", ""]
    for i in context_ids:
        r = rows[i]
        bits = []
        if r["approach"]["text"]:
            bits.append(f"proposes {r['approach']['text']}")
        if r["methods"]["text"]:
            bits.append(f"uses {r['methods']['text']}")
        if r["datasets"]["text"]:
            bits.append(f"on {r['datasets']['text']}")
        line = f"- **{r['title']}** ({r['year'] or 'n.d.'}) {_tag(order, i)}" + (": " + ", ".join(bits) if bits else "")
        if r["best_result"]["text"]:
            line += f". Best reported result: {r['best_result']['text']}"
        md.append(line + ".")
    md.append("")

    md += ["## 4. Proposed methodology", ""]
    if gap["type"] == "combination":
        avail = {1.0: "publicly available", 0.0: "not publicly available — access must be requested",
                 0.5: "availability unknown — confirm access early"}[is_public("datasets", dataset)]
        md += [f"- **Data:** {dataset} ({avail}).",
               f"- **Method under test:** {method}" + (f", following its use in {', '.join(_tag(order, i) for i in with_method[:3])}"
                                                       if with_method else "") + ".",
               f"- **Baselines:** {', '.join(baselines) if baselines else 're-implement the strongest method reported on this dataset'}"
               + (f", as reported in {', '.join(_tag(order, i) for i in on_dataset[:3])}" if on_dataset else "") + ".",
               f"- **Metrics:** {', '.join(metric_list)} (the metrics most used on this dataset in your library).",
               "- **Protocol:** use the same train/test split or cross-validation scheme as the baseline papers, "
               "keep subjects/speakers disjoint between splits, and report mean ± standard deviation over folds.",
               "- **Analysis:** test significance against each baseline (e.g. paired test over folds) and run an "
               "ablation to show what part of the method drives any gain.", ""]
    elif gap["type"] == "contradiction":
        ct = next((e for e in gap.get("evidence", []) if e.get("type") == "contradiction"), None)
        md += [f"- **Replicate** {method or 'the method'} on {dataset} under each protocol reported by the conflicting papers"
               + (f" ({', '.join(_tag(order, e['paper_id']) for e in gap['evidence'] if e.get('paper_id'))})" if ct else "") + ".",
               "- **Control** one factor at a time: split strategy, subject overlap, preprocessing, class balance.",
               f"- **Report** {', '.join(metric_list)} for every setting so the source of the difference is visible.", ""]
    else:
        md += [f"- **Scope:** {problem}.",
               "- **Design:** turn the shared limitation into an explicit experimental variable and measure its effect "
               "against the methods in Section 3.",
               f"- **Metrics:** {', '.join(metric_list)}.", ""]

    quotes = [e for e in gap.get("evidence", []) if e.get("type") in ("limitation", "future_work", "contradiction")
              and e.get("paper_id") in papers]
    md += ["## 5. Supporting evidence", ""]
    if quotes:
        for e in quotes[:6]:
            label = {"limitation": "Limitation", "future_work": "Future work", "contradiction": "Reported result"}[e["type"]]
            md.append(f"> **{label}** {_tag(order, e['paper_id'])}: “{e['text']}”")
            md.append("")
    else:
        md += ["No paper states this gap explicitly. The case rests on the coverage pattern in Section 1, so the wider "
               "literature check in Section 6 matters most.", ""]

    md += ["## 6. Wider literature check", ""]
    if check:
        md += [f"**Verdict: {check['verdict']}.** {check['summary']}", ""]
        for w in check.get("works", [])[:5]:
            md.append(f"- {w['title']} ({w.get('year') or 'n.d.'}, {w.get('citation_count') or 0} citations)"
                      + (f" — https://doi.org/{w['doi']}" if w.get("doi") else ""))
        md += ["", f"*{check['note']}*", ""]
    else:
        md += ["Not run yet. Use **Check wider literature** on this gap before committing to it.", ""]

    md += ["## 7. Risks and limitations", ""]
    risks = []
    if gap.get("tier") == "under_explored":
        risks.append("The gap is structural only (no paper explicitly calls for it); it may be absent for a good reason, "
                     "such as the method being unsuitable for this data.")
    if check.get("verdict") == "explored":
        risks.append("The wider literature already covers this combination; novelty must come from a different angle.")
    for i in on_dataset[:3]:
        for lim in rows[i]["limitations"]["items"][:1]:
            risks.append(f"Known limitation in prior work {_tag(order, i)}: “{lim}”")
    if gap["type"] == "combination" and is_public("datasets", dataset) == 0.0:
        risks.append(f"{dataset} is not publicly available; data access could delay the project.")
    md += [f"- {r}" for r in risks or ["No specific risks were extracted from the corpus."]] + [""]

    md += ["## 8. Expected contribution", ""]
    if gap["type"] == "combination":
        md += [f"The first evaluation of {method} on {dataset} for {problem} within this body of work, with results "
               "directly comparable to the baselines above.", ""]
    elif gap["type"] == "contradiction":
        md += ["A reproducible reference result and an explanation of why published numbers disagree.", ""]
    else:
        md += ["Evidence on an issue several independent papers have flagged but not resolved.", ""]

    md += ["## References", ""]
    for pid, n in sorted(order.items(), key=lambda x: x[1]):
        p = papers[pid]
        authors = rows[pid]["authors"]
        who = (authors[0] + (" et al." if len(authors) > 1 else "")) if authors else "Unknown authors"
        md.append(f"[P{n}] {who} ({p.year or 'n.d.'}). {p.title}." + (f" https://doi.org/{p.doi}" if p.doi else ""))
    return {"markdown": "\n".join(md), "gap_id": gap.get("id"), "references": len(order)}
