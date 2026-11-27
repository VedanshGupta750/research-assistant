"use client";
import { useEffect, useRef, useState } from "react";
import { ArrowRight, ArrowSquareOut, BookOpenText, ChartBar, CheckCircle, DownloadSimple, Globe, MagnifyingGlass, Question, SlidersHorizontal, Star, Target, WarningCircle } from "@phosphor-icons/react";
import { api } from "@/lib/api";
import CoverageMap, { type Focus } from "./CoverageMap";
import Markdown from "./Markdown";
import Passage from "./Passage";
import "./Analysis.css";
import "./Workspace.css";

const NAMES = ["novelty", "sparsity", "importance", "feasibility", "temporal", "evidence", "opportunity", "contradiction"];
const COMPONENT_HELP: Record<string, string> = {
  novelty: "How different this is from combinations already explored in your library.",
  sparsity: "How empty this cell is compared with how full you would expect it to be.",
  importance: "How many relevant papers, and how cited, sit around this gap.",
  feasibility: "Whether the dataset and method are available to actually run the study.",
  temporal: "How recent the surrounding work is. Missing dates count as neutral.",
  evidence: "Independent papers that explicitly name this in limitations or future work.",
  opportunity: "Use of the method elsewhere, which suggests it could transfer here.",
  contradiction: "Strength of conflicting results between independent papers.",
};
const TYPE_LABEL: Record<string, string> = { limitation: "Limitation", future_work: "Future work", contradiction: "Conflicting result", sparsity: "Corpus coverage", related_context: "Related context" };
const KIND_LABEL: Record<string, string> = { combination: "Untested combination", evidence_cluster: "Repeated open problem", contradiction: "Conflicting results" };
export const VERDICTS: Record<string, { label: string; help: string }> = {
  open: { label: "Open in the literature", help: "No indexed paper mentions these terms together. Likely a genuine gap." },
  sparse: { label: "Barely explored", help: "A handful of papers exist. Read them to see if they answer the question." },
  explored: { label: "Already studied", help: "Many papers exist. Your library is missing them, so this is probably not a gap." },
  unchecked: { label: "Needs a manual search", help: "Too broad for a keyword check. Read the statements and search by hand." },
};

export default function Gaps({ selected, onGap, onProposal, focusGapId, reloadPapers }: {
  selected: number[]; onGap?: (id: number) => void; onProposal: (id: number) => void; focusGapId?: number | null; reloadPapers: () => void;
}) {
  const [topic, setTopic] = useState("");
  const [res, setRes] = useState<any>(null);
  const [w, setW] = useState<Record<string, number>>(Object.fromEntries(NAMES.map((n) => [n, 0.125])));
  const [busy, setBusy] = useState(false);
  const [loadingLatest, setLoadingLatest] = useState(true);
  const [err, setErr] = useState("");
  const [chunk, setChunk] = useState<number | null>(null);
  const [checking, setChecking] = useState<Set<number>>(new Set());
  const [checkErr, setCheckErr] = useState<Record<number, string>>({});
  const [hideExplored, setHideExplored] = useState(false);
  const [focus, setFocus] = useState<Focus>(null);
  const mapRef = useRef<HTMLDivElement>(null);
  const weightTotal = NAMES.reduce((t, n) => t + w[n], 0);
  const weightPercent = (n: string) => weightTotal > 0 ? (w[n] / weightTotal * 100).toFixed(1) : "0.0";

  useEffect(() => {
    let live = true;
    api("/research-gaps/latest").then((r) => { if (live && r.run) setRes(r.run); }).catch(() => {}).finally(() => { if (live) setLoadingLatest(false); });
    return () => { live = false; };
  }, []);
  useEffect(() => {
    if (!focusGapId || !res) return;
    window.setTimeout(() => document.getElementById(`gap-${focusGapId}`)?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
  }, [focusGapId, res]);

  async function go(e: React.FormEvent) {
    e.preventDefault();
    if (weightTotal <= 0) { setErr("Choose at least one scoring weight above zero."); return; }
    setErr(""); setBusy(true); setCheckErr({});
    try { setRes(await api("/research-gaps", { body: { topic: topic || null, paper_ids: selected.length ? selected : null, weights: w } })); }
    catch (e: any) { setErr(e.message); }
    finally { setBusy(false); }
  }
  async function check(id: number) {
    setChecking((s) => new Set(s).add(id)); setCheckErr((m) => ({ ...m, [id]: "" }));
    try {
      const result = await api(`/research-gaps/${id}/check-literature`, { method: "POST" });
      setRes((r: any) => ({ ...r, gaps: r.gaps.map((g: any) => g.id === id ? { ...g, literature_check: result } : g) }));
    } catch (e: any) { setCheckErr((m) => ({ ...m, [id]: e.message })); }
    finally { setChecking((s) => { const n = new Set(s); n.delete(id); return n; }); }
  }
  async function checkTop() {
    for (const g of res.gaps.slice(0, 5)) if (g.id && !g.literature_check) await check(g.id);
  }
  function showInMap(g: any) {
    setFocus({ problem: g.problem, dataset: g.dataset, method: g.method });
    mapRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const enough = selected.length === 0 || selected.length >= 3;
  const ranks: Record<number, number> = {};
  (res?.gaps || []).forEach((g: any, i: number) => { if (g.id) ranks[g.id] = i + 1; });
  const visible = (res?.gaps || []).filter((g: any) => !(hideExplored && g.literature_check?.verdict === "explored"));
  const checked = (res?.gaps || []).filter((g: any) => g.literature_check);
  const counts = { open: 0, sparse: 0, explored: 0, unchecked: 0 } as Record<string, number>;
  checked.forEach((g: any) => { counts[g.literature_check.verdict] += 1; });

  return <div className="analysis-screen gaps-screen">
    <form className="gap-query-panel" onSubmit={go}>
      <label htmlFor="gap-topic" className="analysis-eyebrow">Focus your exploration <span className="gap-optional">Optional</span></label>
      <div className="gap-topic-row"><div className="gap-topic-input"><MagnifyingGlass size={19} /><input id="gap-topic" type="text" placeholder="e.g. Parkinson’s voice detection" value={topic} onChange={(e) => setTopic(e.target.value)} /></div><button className="btn" disabled={busy || !enough || weightTotal <= 0}>{busy ? "Analysing papers…" : res ? "Run again" : "Find research gaps"}{!busy && <ArrowRight size={17} />}</button></div>
      <p className="muted gap-scope">Scope: {selected.length ? `${selected.length} selected paper${selected.length === 1 ? "" : "s"}` : "all ready papers"} · At least 3 papers required.</p>
      <details className="gap-weight-settings"><summary><SlidersHorizontal size={17} />Adjust what counts most</summary><p className="muted">Each gap's score is a weighted sum of eight signals. Percentages show each signal's share. Run again to apply.</p><div className="gap-weight-grid">{NAMES.map((n) => <label className="gap-weight" key={n} title={COMPONENT_HELP[n]}><span>{n}</span><input type="range" min={0} max={1} step={0.025} value={w[n]} aria-valuetext={`${weightPercent(n)}% of scoring weight`} onChange={(e) => setW({ ...w, [n]: +e.target.value })} /><output>{weightPercent(n)}%</output></label>)}</div>{weightTotal <= 0 && <p className="err" role="alert">Choose at least one weight above zero.</p>}</details>
    </form>

    <HowItWorks />
    {err && <div className="err analysis-error" role="alert"><WarningCircle size={18} />{err}</div>}
    {busy && <div className="analysis-loading" role="status"><span className="analysis-loading-line" /><span className="analysis-loading-line" /><span className="analysis-loading-line" /><p>Mapping methods against datasets, reading limitations and future work, and scoring candidates…</p></div>}
    {!res && !busy && !loadingLatest && <div className="analysis-empty"><span className="analysis-empty-icon"><Target size={31} weight="light" /></span><h2>Find what the research has not done yet</h2><p>The detector maps every method against every dataset, finds the empty combinations surrounded by active work, and backs them with what the papers themselves say is missing. You can then check each one against 250 million indexed papers.</p><span className="analysis-empty-note">Coverage map · Evidence from your papers · Wider-literature check</span></div>}
    {res?.error && !busy && <div className="analysis-empty"><WarningCircle size={27} /><h2>More research context is needed</h2><p>{res.error}</p></div>}

    {res && !res.error && !busy && <>
      <div className="gap-results-intro"><div><h2>{res.gaps.length} candidate gap{res.gaps.length === 1 ? "" : "s"}</h2><p className="muted">Ranked within {res.corpus_size} papers{res.scope && res.scope !== "selected/all processed papers" ? ` about “${res.scope}”` : ""}.</p></div>
        <div className="ws-actions">
          <label className="ws-toggle"><input type="checkbox" checked={hideExplored} onChange={(e) => setHideExplored(e.target.checked)} />Hide gaps already studied elsewhere</label>          <button className="btn ghost small" onClick={() => void checkTop()} disabled={checking.size > 0 || !res.gaps.length}><Globe size={16} />{checking.size ? "Checking…" : "Check top 5 in the literature"}</button>
        </div>
      </div>
      {checked.length > 0 && <div className="gap-verdict-summary" role="status"><Globe size={18} /><span>Checked {checked.length} of {res.gaps.length} against OpenAlex: <b className="v-open">{counts.open} open</b> · <b className="v-sparse">{counts.sparse} barely explored</b> · <b className="v-explored">{counts.explored} already studied</b>{counts.unchecked ? ` · ${counts.unchecked} need a manual search` : ""}.</span></div>}

      {res.gaps.length === 0 && <div className="analysis-empty"><h2>No candidates found for this scope</h2><p>Try a broader topic, include more papers, or check the Matrix tab to see what was extracted.</p></div>}
      <div className="gap-candidates">{visible.map((g: any) => <GapCard key={g.id ?? g.description} g={g} rank={ranks[g.id] || 0} weights={g.weights || res.weights}
        checking={checking.has(g.id)} checkError={checkErr[g.id]} onCheck={() => check(g.id)} onSource={setChunk}
        onProposal={() => onProposal(g.id)} onRead={onGap ? () => onGap(g.id) : undefined} onMap={g.type === "combination" && res.coverage ? () => showInMap(g) : undefined}
        reloadPapers={reloadPapers} highlighted={focusGapId === g.id} />)}</div>

      {res.coverage && <div ref={mapRef} className="gap-map-anchor"><CoverageMap key={res.run_id} coverage={res.coverage} gapRanks={ranks} focus={focus} onOpenGap={(id) => document.getElementById(`gap-${id}`)?.scrollIntoView({ behavior: "smooth", block: "start" })} /></div>}
      <p className="analysis-notice gap-disclaimer"><WarningCircle size={18} /><span>Scores rank candidates within your papers only. A gap is only a gap if the wider literature agrees, so use <b>Check wider literature</b> and read the sources before building on one.</span></p>
    </>}
    {chunk !== null && <Passage chunkId={chunk} onClose={() => setChunk(null)} />}
  </div>;
}

function HowItWorks() {
  return <details className="gap-how"><summary><Question size={17} />How are research gaps found?</summary>
    <ol>
      <li><b>Map the field.</b> Every paper's research problem, datasets and methods are extracted and placed in a dataset × method grid per problem (the coverage map below).</li>
      <li><b>Find meaningful holes.</b> An empty cell counts only when its dataset and its method are each used by other papers nearby. Someone has the data and someone has the method, but nobody combined them.</li>
      <li><b>Look for evidence.</b> Limitation and future-work sentences that name the dataset and method, repeated issues across independent papers, and conflicting reported results all strengthen a candidate.</li>
      <li><b>Score transparently.</b> Eight named signals are combined with weights you can change. Candidates without any textual evidence are marked “structural only” and scored lower.</li>
      <li><b>Check the wider literature.</b> OpenAlex is asked how many indexed papers mention the same terms together, so you can tell a real gap from a gap in your reading list.</li>
    </ol>
  </details>;
}

function GapCard({ g, rank, weights, checking, checkError, onCheck, onSource, onProposal, onRead, onMap, reloadPapers, highlighted }: any) {
  const lc = g.literature_check;
  const breakdown = g.score_breakdown;
  const evidence = (g.evidence || []).filter((e: any) => e.type !== "sparsity");
  const direct = evidence.filter((e: any) => e.type !== "related_context");
  return <article className={`gap-candidate gap-card${highlighted ? " is-highlighted" : ""}`} id={g.id ? `gap-${g.id}` : undefined}>
    <div className="gap-candidate-rank"><span className="gap-rank-label">Gap {String(rank).padStart(2, "0")}</span><strong>{Number(g.score).toFixed(3)}</strong><span>score · 0–1</span><span className="gap-confidence">{g.confidence} confidence</span></div>
    <div className="gap-candidate-main">
      <div className="gap-chips">
        <span className="gap-kind">{KIND_LABEL[g.type] || g.type}</span>
        <span className={`gap-tier ${g.tier}`}><span />{g.tier === "evidence_backed" ? "Backed by the papers' own words" : "Structural only, no paper asks for it"}</span>
        {lc && <span className={`verdict-chip v-${lc.verdict}`} title={VERDICTS[lc.verdict]?.help}><Globe size={13} />{VERDICTS[lc.verdict]?.label}</span>}
      </div>
      <h3>{g.headline || g.description}</h3>
      {g.reasons?.length > 0 && <div className="gap-why"><h4>Why this may be a gap</h4><ul>{g.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul></div>}
      {g.research_question && <div className="gap-rq"><span>Suggested research question</span><p>{g.research_question}</p></div>}
      {g.rationale && <Markdown className="gap-rationale">{g.rationale}</Markdown>}

      <LiteraturePanel lc={lc} checking={checking} error={checkError} onCheck={onCheck} reloadPapers={reloadPapers} />

      <div className="gap-actions">
        <button className="btn small" onClick={onProposal}><BookOpenText size={15} />Draft a proposal</button>
        {onMap && <button className="btn ghost small" onClick={onMap}><Star size={15} />Show on coverage map</button>}
        {onRead && g.id && <button className="btn ghost small" onClick={onRead}>Papers to read<ArrowRight size={15} /></button>}
      </div>

      {evidence.length > 0 && <details className="gap-score-details"><summary>Evidence from your papers ({direct.length} direct{evidence.length > direct.length ? `, ${evidence.length - direct.length} related` : ""})</summary>
        <div className="gap-evidence-list">{evidence.map((e: any, j: number) => <div className={`gap-evidence ${e.type === "related_context" ? "related-context" : ""}`} key={j}>{e.chunk_id ? <button className="analysis-evidence-source" onClick={() => onSource(e.chunk_id)}><span className="gap-evidence-kind">{TYPE_LABEL[e.type] || e.type}</span><span className="gap-evidence-text">{e.text}</span><span className="analysis-evidence-footer"><span>{e.paper_title}{e.page ? ` · Page ${e.page}` : ""}</span><ArrowRight size={16} /></span></button> : <blockquote><span className="gap-evidence-kind">{TYPE_LABEL[e.type] || e.type}</span><p>{e.text}</p><span className="muted">{e.paper_title}</span></blockquote>}{e.type === "related_context" && <p className="gap-context-note">Background only; does not establish this specific gap.</p>}</div>)}</div>
      </details>}

      <details className="gap-score-details"><summary><ChartBar size={16} />How the score was calculated</summary>
        {breakdown && <p className="gap-score-formula">Weighted sum <strong>{Number(breakdown.weighted_sum).toFixed(4)}</strong> × evidence factor <strong>{Number(breakdown.penalty).toFixed(2)}</strong> = <strong>{Number(g.score).toFixed(4)}</strong>{breakdown.penalty < 1 ? " (lowered because no paper explicitly supports it)" : ""}</p>}
        {g.support && <p className="gap-score-note">{g.support.paper_count} surrounding papers · {g.support.evidence_paper_count} with direct evidence · {g.support.dated_paper_count} with publication dates. Confidence: one direct source is Low, two Medium, three or more High.</p>}
        <div className="gap-component-grid">{NAMES.map((n) => {
          const value = Number(g.components?.[n] || 0); const weight = Number(weights?.[n] || 0);
          const contribution = Number(breakdown?.contributions?.[n] ?? value * weight);
          return <div className="gap-component" key={n}><span>{n}<small>{(weight * 100).toFixed(1)}% weight</small></span><meter min={0} max={1} value={value} aria-label={`${n}: ${COMPONENT_HELP[n]}`} /><span>{value.toFixed(2)}<small>+{contribution.toFixed(3)}</small></span><p className="gap-component-help">{COMPONENT_HELP[n]}</p></div>;
        })}</div>
      </details>
    </div>
  </article>;
}

function LiteraturePanel({ lc, checking, error, onCheck, reloadPapers }: any) {
  const [importing, setImporting] = useState<string | null>(null);
  const [imported, setImported] = useState<Set<string>>(new Set());
  const [msg, setMsg] = useState("");
  async function importWork(w: any) {
    setImporting(w.external_id); setMsg("");
    try { await api("/papers/import", { body: w }); setImported((s) => new Set(s).add(w.external_id)); setMsg(w.pdf_url ? "Imported. The open-access PDF is processing; run gaps again once it is ready." : "Imported as metadata only (no open-access PDF)."); reloadPapers(); }
    catch (e: any) { setMsg(e.message); } finally { setImporting(null); }
  }
  if (!lc) return <div className="gap-lit gap-lit-empty">
    <Globe size={20} /><div><b>Is this a gap in the field, or only in your library?</b><p>Search OpenAlex for published papers that mention these terms together.</p>{error && <p className="err">{error}</p>}</div>
    <button className="btn ghost small" onClick={onCheck} disabled={checking}>{checking ? "Checking…" : "Check wider literature"}</button>
  </div>;
  return <div className={`gap-lit v-${lc.verdict}`}>
    <div className="gap-lit-head">{lc.verdict === "explored" ? <WarningCircle size={20} /> : <CheckCircle size={20} />}<div><b>{VERDICTS[lc.verdict]?.label}</b><p>{lc.summary}</p></div>
      <button className="btn ghost small" onClick={onCheck} disabled={checking}>{checking ? "Checking…" : "Recheck"}</button></div>
    {lc.works?.length > 0 && <ul className="gap-lit-works">{lc.works.map((w: any) => <li key={w.external_id}>
      <div><span className="gap-lit-title">{w.title}</span><span className="muted">{[w.authors?.[0] && `${w.authors[0]}${w.authors.length > 1 ? " et al." : ""}`, w.year, `${w.citation_count ?? 0} citations`].filter(Boolean).join(" · ")}</span></div>
      <div className="gap-lit-act">{w.url && <a className="icon-btn" href={w.doi ? `https://doi.org/${w.doi}` : w.url} target="_blank" rel="noopener noreferrer" aria-label={`Open ${w.title}`}><ArrowSquareOut size={17} /></a>}
        <button className="btn ghost small" disabled={importing !== null || imported.has(w.external_id)} onClick={() => void importWork(w)}><DownloadSimple size={14} />{imported.has(w.external_id) ? "Imported" : importing === w.external_id ? "Importing…" : "Import"}</button></div>
    </li>)}</ul>}
    {msg && <p className="gap-lit-msg" role="status">{msg}</p>}
    <p className="gap-lit-note">{lc.note}{lc.query && <> Query: <code>{lc.query}</code></>}</p>
  </div>;
}
