"""Check a candidate gap against the wider literature (OpenAlex, ~250M indexed works, no key needed).

A gap found inside an uploaded corpus only says "your papers don't cover this". To call it a research gap we must
also ask whether anyone else has published on it. We count indexed works whose title/abstract mention ALL the
gap's key terms together, and compare with the count for the broader context (the dataset or problem alone).

Verdicts (plain-language, deliberately conservative):
  open      - no indexed work mentions all the terms together: worth a closer search, likely a real gap
  sparse    - a handful do: partially explored, read them to see if they really answer the question
  explored  - many do: your corpus is missing this literature; probably not a gap
"""
import re
import time
import unicodedata

import httpx

from .extraction import DICT
from .paper_search import UA

OPENALEX = "https://api.openalex.org/works"
_CACHE: dict[str, tuple[float, dict]] = {}
_TTL = 6 * 3600
SPARSE_MAX = 5


def _phrase(term: str) -> str:
    term = unicodedata.normalize("NFKC", term or "")
    term = re.sub(r"[‐-―−]", "-", term)
    term = re.sub(r'["\\,|:()]', " ", term)  # commas/pipes split OpenAlex filters
    term = re.sub(r"\s+", " ", term).strip()
    return f'"{term}"' if " " in term or "-" in term else term


def _synonyms(term: str) -> list[str]:
    """The term plus its known aliases, so 'Italian Parkinson's Voice and Speech' also matches its short forms."""
    for kind in ("datasets", "methods", "problems"):
        spec = DICT.get(kind, {}).get(term)
        if spec is not None:
            syns = spec["syn"] if isinstance(spec, dict) else spec
            out, seen = [], set()
            for a in [term] + [s for s in syns if len(s) >= 3]:
                key = re.sub(r"[^a-z0-9]", "", a.casefold())  # search is case- and punctuation-insensitive
                if a.strip() and key not in seen:
                    seen.add(key); out.append(a.strip())
            return out[:5]
    return [term]


def _group(term: str) -> str:
    alts = [_phrase(a) for a in _synonyms(term)]
    alts = [a for a in alts if a]
    return alts[0] if len(alts) == 1 else "(" + " OR ".join(alts) + ")"


def _query(terms: list[str]) -> str:
    return " AND ".join(_group(t) for t in terms if t and t.strip())


def _search(terms: list[str], per_page: int = 5) -> dict:
    q = _query(terms)
    if not q:
        return {"count": 0, "works": []}
    hit = _CACHE.get(f"{per_page}|{q}")
    if hit and time.time() - hit[0] < _TTL:
        return hit[1]
    r = httpx.get(OPENALEX, headers=UA, timeout=20,
                  params={"filter": f"title_and_abstract.search:{q}", "per-page": per_page,
                          "sort": "cited_by_count:desc",
                          "select": "id,display_name,publication_year,cited_by_count,doi,open_access,authorships"})
    r.raise_for_status()
    data = r.json()
    works = [{"source": "openalex", "external_id": w["id"].rsplit("/", 1)[-1], "title": w.get("display_name"),
              "year": w.get("publication_year"), "citation_count": w.get("cited_by_count"),
              "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
              "pdf_url": (w.get("open_access") or {}).get("oa_url"),
              "authors": [a["author"]["display_name"] for a in w.get("authorships", [])][:6],
              "url": w.get("doi") or w.get("id"), "abstract": ""}
             for w in data.get("results", [])]
    out = {"count": int(data.get("meta", {}).get("count") or 0), "works": works}
    _CACHE[f"{per_page}|{q}"] = (time.time(), out)
    return out


def check_gap(gap: dict) -> dict:
    """Return a literature verdict for one gap payload produced by gaps.detect_gaps."""
    if gap.get("type") == "combination":
        exact_terms = [gap["method"], gap["dataset"]]
        context_terms = [gap["dataset"]]
        problem_terms = [gap["method"], _problem_keyword(gap.get("problem"))]
    elif gap.get("type") == "contradiction":
        exact_terms = [t for t in [gap.get("method"), gap.get("dataset")] if t]
        context_terms = [gap.get("dataset")] if gap.get("dataset") else exact_terms[:1]
        problem_terms = []
    else:  # evidence cluster: the theme's specific technical terms, inside the problem's field
        # Two phrases plus the field: three specific phrases AND-ed together almost always return zero.
        exact_terms = [t for t in gap.get("literature_query") or [] if t][:2]
        context_terms = exact_terms[:1]
        problem_terms = []
        field = _problem_keyword(gap.get("problem"))
        if len(exact_terms) < 2:
            return {"verdict": "unchecked", "exact_count": None, "query": "", "context_count": 0,
                    "context_terms": [], "with_problem_count": None, "works": [], "source": "OpenAlex",
                    "checked_at": int(time.time()),
                    "summary": "This theme does not name specific methods or datasets, so a keyword search would "
                               "only measure how big the field is. Read the quoted statements and search manually.",
                    "note": "Text-based themes need specific terms to check; add an LLM key for better search phrases."}
        if field:
            exact_terms = exact_terms + [field]
    exact = _search(exact_terms)
    context = _search(context_terms, per_page=1) if context_terms else {"count": 0}
    with_problem = _search([t for t in problem_terms if t], per_page=1) if all(problem_terms) and problem_terms else None
    n = exact["count"]
    terms_label = " + ".join(t for t in exact_terms if t)
    if gap.get("type") == "contradiction":
        verdict = "explored" if n > SPARSE_MAX else "sparse" if n else "open"
        summary = (f"{n} indexed works mention {terms_label}. The conflict is about results, so read the most cited "
                   "ones to see which protocol they follow." if n else
                   f"No indexed works mention {terms_label} together; the disagreement in your corpus may be unexamined.")
    elif n == 0:
        verdict = "open"
        summary = (f"No indexed work mentions {terms_label} together"
                   + (f", although {context['count']:,} works mention {context_terms[0]}" if context.get("count") else "")
                   + ". This looks like a genuine open gap — confirm with a targeted search before relying on it.")
    elif n <= SPARSE_MAX:
        verdict = "sparse"
        summary = (f"Only {n} indexed work{'s' if n != 1 else ''} mention{'' if n != 1 else 's'} {terms_label} together. "
                   "The area is barely explored: read them to see whether they actually evaluate this combination.")
    else:
        verdict = "explored"
        summary = (f"{n:,} indexed works already mention {terms_label} together. Your library is missing this "
                   "literature, so this is probably not a research gap. Import the most cited ones to update the analysis.")
    return {"verdict": verdict, "summary": summary, "exact_count": n, "query": _query(exact_terms),
            "context_count": context.get("count", 0), "context_terms": context_terms,
            "with_problem_count": with_problem["count"] if with_problem else None,
            "works": exact["works"], "source": "OpenAlex", "checked_at": int(time.time()),
            "note": "Counts are keyword co-occurrence in titles/abstracts, not proof that a paper evaluates this exact "
                    "combination. Treat them as a guide for where to read next."}


_STOP = set("""a an the of for in on to and or with without from by via using use used based towards toward this that these
those is are was were be been being it its their our we they can could should would may might more most less further future
work research study studies paper papers approach approaches method methods model models data dataset datasets results
limitation limitations however also such than other only not no as at into between across within new novel""".split())


def _keywords(text: str) -> list[str]:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-']{2,}", text) if w.lower() not in _STOP]
    seen, out = set(), []
    for w in words:
        if w.lower() not in seen:
            seen.add(w.lower()); out.append(w)
    return out


def _problem_keyword(problem: str | None) -> str:
    words = _keywords(problem or "")
    return " ".join(words[:2]) if words else ""
