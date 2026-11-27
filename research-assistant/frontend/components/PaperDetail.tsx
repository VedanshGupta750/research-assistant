"use client";
import { useEffect, useState } from "react";
import { ArrowSquareOut, X } from "@phosphor-icons/react";
import { api } from "@/lib/api";
import Passage from "./Passage";
import "./Workspace.css";

const TEXT_FIELDS: [string, string][] = [["research_problem", "Research problem"], ["methodology", "Methodology"], ["experimental_setup", "Experimental setup"]];
const LIST_FIELDS: [string, string][] = [["objectives", "Objectives"], ["research_questions", "Research questions"], ["contributions", "Contributions"], ["results", "Key results"], ["limitations", "Limitations"], ["future_work", "Future work"]];
const HOW: Record<string, string> = { rule: "rules", ner: "dictionary", llm: "LLM", hybrid: "LLM + dictionary" };

export default function PaperDetail({ paperId, onClose }: { paperId: number; onClose: () => void }) {
  const [p, setP] = useState<any>(null);
  const [err, setErr] = useState("");
  const [chunk, setChunk] = useState<number | null>(null);
  useEffect(() => { api(`/papers/${paperId}`).then(setP).catch((e) => setErr(e.message)); }, [paperId]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && chunk === null) onClose(); };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  }, [onClose, chunk]);
  const f = p?.fields || {};
  const how = (k: string) => f[k]?.method ? <small className="pd-how">via {HOW[f[k].method] || f[k].method}</small> : null;
  const src = (id?: number | null, n = 1) => id ? <button type="button" className="analysis-source-number" onClick={() => setChunk(id)} aria-label="Open source passage">{n}</button> : null;

  return <><div className="pd-overlay" onClick={onClose}>
    <aside className="pd-drawer" role="dialog" aria-modal="true" aria-label="Paper details" onClick={(e) => e.stopPropagation()}>
      <div className="pd-head"><span className="ws-eyebrow">Paper details</span><button className="icon-btn" onClick={onClose} aria-label="Close"><X size={20} /></button></div>
      {err && <p className="err">{err}</p>}
      {!p && !err && <div className="analysis-loading"><span className="analysis-loading-line" /><span className="analysis-loading-line" /></div>}
      {p && <div className="pd-body">
        <h2>{p.title}</h2>
        <p className="pd-meta">{[(p.authors || []).join(", "), p.year, p.venue].filter(Boolean).join(" · ") || "No metadata extracted"}</p>
        {p.doi && <a className="pd-doi" href={`https://doi.org/${p.doi}`} target="_blank" rel="noopener noreferrer">doi:{p.doi} <ArrowSquareOut size={14} /></a>}
        {p.status !== "ready" && <p className="analysis-notice">Status: {p.status}{p.error ? ` — ${p.error}` : ""}</p>}
        {p.abstract && <section><h3>Abstract</h3><p className="pd-abstract">{p.abstract}</p></section>}
        {[["problems", "Problem label"], ["methods", "Methods"], ["datasets", "Datasets"], ["metrics", "Metrics"]].map(([k, label]) => (f[k]?.value || []).length > 0 && <section key={k}><h3>{label} {how(k)}</h3>
          <div className="lit-chips">{f[k].value.map((x: any) => <span key={x.name} className={`lit-chip${x.role === "proposed" ? " is-proposed" : ""}`}>{x.name}{x.role === "proposed" ? " · proposed" : x.role === "baseline" ? " · baseline" : ""}{x.chunk_id ? <button type="button" className="pd-chip-src" onClick={() => setChunk(x.chunk_id)} aria-label={`Source for ${x.name}`}>↗</button> : null}</span>)}</div></section>)}
        {TEXT_FIELDS.map(([k, label]) => f[k]?.value?.text && <section key={k}><h3>{label} {how(k)}</h3><p>{f[k].value.text} {src(f[k].value.chunk_id)}</p></section>)}
        {LIST_FIELDS.map(([k, label]) => (f[k]?.value || []).length > 0 && <section key={k}><h3>{label} {how(k)}</h3><ul className="pd-list">{f[k].value.map((x: any, i: number) => <li key={i}>{x.text} {src(x.chunk_id, i + 1)}</li>)}</ul></section>)}
        {(f.keywords?.value || []).length > 0 && <section><h3>Keywords</h3><div className="lit-chips">{f.keywords.value.map((k: string) => <span key={k} className="lit-chip">{k}</span>)}</div></section>}
        {!Object.keys(f).length && p.status === "ready" && <p className="muted">Nothing was extracted from this paper.</p>}
      </div>}
    </aside>
  </div>
  {chunk !== null && <Passage chunkId={chunk} onClose={() => setChunk(null)} />}</>;
}
