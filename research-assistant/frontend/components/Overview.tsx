"use client";
import { useEffect, useState } from "react";
import { ArrowClockwise, ArrowRight, CheckCircle, Lightbulb, Target, WarningCircle } from "@phosphor-icons/react";
import { api } from "@/lib/api";
import "./Analysis.css";
import "./Workspace.css";

type Count = { name: string; count: number };
const FIELD_LABEL: Record<string, string> = { research_problem: "Research problem", methods: "Methods", datasets: "Datasets", result_records: "Numeric results", limitations: "Limitations", future_work: "Future work", contributions: "Contributions" };
const VERDICT: Record<string, string> = { open: "Open in the literature", sparse: "Barely explored", explored: "Already studied", unchecked: "Needs a manual search" };

export default function Overview({ go, refreshKey }: { go: (tab: string, gapId?: number) => void; refreshKey: number }) {
  const [o, setO] = useState<any>(null);
  const [err, setErr] = useState("");
  const [retrying, setRetrying] = useState<number | null>(null);
  const load = () => api("/overview").then((r) => { setO(r); setErr(""); }).catch((e) => setErr(e.message));
  useEffect(() => { void load(); }, [refreshKey]);
  async function retry(id: number) {
    setRetrying(id);
    try { await api(`/papers/${id}/retry`, { method: "POST" }); await load(); } catch (e: any) { setErr(e.message); } finally { setRetrying(null); }
  }
  if (err && !o) return <div className="err analysis-error" role="alert"><WarningCircle size={18} />{err}</div>;
  if (!o) return <div className="analysis-loading" role="status"><span className="analysis-loading-line" /><span className="analysis-loading-line" /><p>Summarising your library…</p></div>;

  const p = o.papers;
  const steps: { text: string; action?: string; tab?: string }[] = [];
  if (p.total === 0) steps.push({ text: "Upload PDFs or import papers to start your library.", action: "Go to Library", tab: "Library" });
  if (p.ready > 0 && p.ready < 3) steps.push({ text: `Gap detection needs at least 3 processed papers; you have ${p.ready}.`, action: "Add papers", tab: "Library" });
  if (p.ready >= 3 && !o.latest_gaps) steps.push({ text: "Your library is ready for gap detection.", action: "Find research gaps", tab: "Gaps" });
  if (o.latest_gaps && o.latest_gaps.top.some((g: any) => !g.verdict)) steps.push({ text: "Check your top gaps against the wider literature before relying on them.", action: "Open gaps", tab: "Gaps" });
  if (!o.extraction.llm) steps.push({ text: "Extraction is running in offline mode (dictionary rules). Adding an LLM key in .env gives much better problems, methods, datasets and limitations, and therefore better gaps." });
  if (p.ready >= 2) steps.push({ text: "Read the literature matrix to compare papers dimension by dimension.", action: "Open matrix", tab: "Matrix" });

  return <div className="analysis-screen overview-screen">
    <div className="ov-stats">
      <Stat label="Papers ready" value={p.ready} note={`${p.total} in library`} />
      <Stat label="Research problems" value={o.problems.length} note="distinct, after normalisation" />
      <Stat label="Methods" value={o.methods.length} note="models and algorithms" />
      <Stat label="Datasets" value={o.datasets.length} note="named data sources" />
      <Stat label="Candidate gaps" value={o.latest_gaps?.count ?? "—"} note={o.latest_gaps ? `latest run, ${o.latest_gaps.corpus_size} papers` : "not run yet"} />
    </div>

    {o.failed_papers.length > 0 && <section className="ws-panel ov-failed" aria-labelledby="failed-heading">
      <div className="ws-panel-head"><div><h2 id="failed-heading"><WarningCircle size={19} /> {o.failed_papers.length} paper{o.failed_papers.length === 1 ? "" : "s"} failed to process</h2><p className="ws-lede">Failed papers are left out of every analysis. Retrying usually fixes temporary errors.</p></div></div>
      <ul className="ov-failed-list">{o.failed_papers.map((f: any) => <li key={f.id}><div><b>{f.title}</b><span>{f.error}</span></div><button className="btn small" disabled={retrying !== null} onClick={() => void retry(f.id)}><ArrowClockwise size={15} />{retrying === f.id ? "Retrying…" : "Retry"}</button></li>)}</ul>
    </section>}

    <div className="ov-grid">
      <section className="ws-panel" aria-labelledby="next-heading">
        <div className="ws-panel-head"><div><span className="ws-eyebrow">Next steps</span><h2 id="next-heading">What to do next</h2></div></div>
        <ul className="ov-steps">{steps.length ? steps.map((s, i) => <li key={i}><Lightbulb size={18} /><span>{s.text}</span>{s.tab && <button className="btn ghost small" onClick={() => go(s.tab!)}>{s.action}<ArrowRight size={14} /></button>}</li>)
          : <li><CheckCircle size={18} /><span>Everything is up to date.</span></li>}</ul>
      </section>
      <section className="ws-panel" aria-labelledby="topgaps-heading">
        <div className="ws-panel-head"><div><span className="ws-eyebrow">Latest gap run</span><h2 id="topgaps-heading">Top research gaps</h2></div>{o.latest_gaps && <button className="btn ghost small" onClick={() => go("Gaps")}>All gaps<ArrowRight size={14} /></button>}</div>
        {o.latest_gaps ? <ol className="ov-gaps">{o.latest_gaps.top.map((g: any, i: number) => <li key={g.id ?? i}><span className="ov-gap-rank">{i + 1}</span><div><button className="ov-gap-title" onClick={() => go("Gaps", g.id)}>{g.headline}</button>
          <span className="ov-gap-meta">Score {Number(g.score).toFixed(3)} · {g.tier === "evidence_backed" ? "evidence-backed" : "structural only"}{g.verdict ? <> · <span className={`verdict-text v-${g.verdict}`}>{VERDICT[g.verdict]}</span></> : " · literature not checked"}</span></div></li>)}</ol>
          : <div className="ws-empty-inline"><Target size={20} /> No gap run yet. {p.ready >= 3 ? <button className="library-text-button" onClick={() => go("Gaps")}>Run gap detection</button> : "Add at least 3 papers first."}</div>}
      </section>
    </div>

    <div className="ov-grid">
      <BarList title="Most used methods" items={o.methods} empty="No methods extracted yet." total={p.ready} />
      <BarList title="Most used datasets" items={o.datasets} empty="No datasets extracted yet." total={p.ready} />
    </div>
    <div className="ov-grid">
      <YearChart years={o.years} />
      <section className="ws-panel" aria-labelledby="quality-heading">
        <div className="ws-panel-head"><div><span className="ws-eyebrow">Extraction quality</span><h2 id="quality-heading">How much was found in each paper</h2>
          <p className="ws-lede">{o.extraction.llm ? `LLM-assisted extraction (${o.extraction.llm}).` : "Offline extraction (dictionary and sentence rules)."} Gaps can only be as good as these fields.</p></div></div>
        <ul className="ov-bars">{Object.entries(o.extraction.coverage).map(([k, v]: any) => <li key={k}><span>{FIELD_LABEL[k] || k}</span><span className="ov-bar" title={`${v} of ${o.extraction.ready} papers`}><i style={{ width: `${o.extraction.ready ? v / o.extraction.ready * 100 : 0}%` }} /></span><span className="ov-bar-n">{v}/{o.extraction.ready}</span></li>)}</ul>
      </section>
    </div>
    {o.problems.length > 0 && <BarList title="Research problems" items={o.problems} empty="" total={p.ready} />}
  </div>;
}

function Stat({ label, value, note }: { label: string; value: number | string; note: string }) {
  return <div className="ov-stat"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>;
}

function BarList({ title, items, empty, total }: { title: string; items: Count[]; empty: string; total: number }) {
  const shown = items.slice(0, 8);
  const max = Math.max(1, ...shown.map((x) => x.count));
  return <section className="ws-panel" aria-label={title}>
    <div className="ws-panel-head"><div><span className="ws-eyebrow">Papers per item</span><h2>{title}</h2></div>{items.length > 8 && <span className="analysis-count">{items.length} total</span>}</div>
    {shown.length ? <ul className="ov-bars">{shown.map((x) => <li key={x.name}><span title={x.name}>{x.name}</span><span className="ov-bar" title={`${x.name}: ${x.count} of ${total} papers`}><i style={{ width: `${x.count / max * 100}%` }} /></span><span className="ov-bar-n">{x.count}</span></li>)}</ul>
      : <div className="ws-empty-inline">{empty}</div>}
  </section>;
}

function YearChart({ years }: { years: { year: number; count: number }[] }) {
  const [hover, setHover] = useState<number | null>(null);
  if (!years.length) return <section className="ws-panel"><div className="ws-panel-head"><div><span className="ws-eyebrow">Timeline</span><h2>Papers by publication year</h2></div></div><div className="ws-empty-inline">No publication years were extracted.</div></section>;
  const first = years[0].year, last = years[years.length - 1].year;
  const all = Array.from({ length: last - first + 1 }, (_, i) => ({ year: first + i, count: years.find((y) => y.year === first + i)?.count || 0 }));
  const max = Math.max(...all.map((y) => y.count));
  const ticks = Array.from(new Set([0, Math.ceil(max / 2), max]));
  return <section className="ws-panel" aria-labelledby="years-heading">
    <div className="ws-panel-head"><div><span className="ws-eyebrow">Timeline</span><h2 id="years-heading">Papers by publication year</h2></div></div>
    <div className="ov-years" role="img" aria-label={`Papers per year from ${first} to ${last}`}>
      <div className="ov-years-axis">{ticks.slice().reverse().map((t) => <span key={t} style={{ bottom: `${max ? t / max * 100 : 0}%` }}>{t}</span>)}</div>
      <div className="ov-years-plot">
        {ticks.map((t) => <i key={t} className="ov-grid-line" style={{ bottom: `${max ? t / max * 100 : 0}%` }} />)}
        {all.map((y) => <div key={y.year} className="ov-year" onMouseEnter={() => setHover(y.year)} onMouseLeave={() => setHover(null)}>
          <span className="ov-year-bar" style={{ height: `${max ? y.count / max * 100 : 0}%` }} />
          {hover === y.year && <span className="ov-tip" role="tooltip"><b>{y.year}</b>{y.count} paper{y.count === 1 ? "" : "s"}</span>}
        </div>)}
      </div>
      <div className="ov-years-labels">{all.map((y, i) => <span key={y.year}>{all.length <= 10 || i % Math.ceil(all.length / 8) === 0 || i === all.length - 1 ? y.year : ""}</span>)}</div>
    </div>
    <details className="coverage-key"><summary>View as table</summary><table className="ov-table"><thead><tr><th>Year</th><th>Papers</th></tr></thead><tbody>{years.map((y) => <tr key={y.year}><td>{y.year}</td><td>{y.count}</td></tr>)}</tbody></table></details>
  </section>;
}
