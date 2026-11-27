"use client";
import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowsClockwise, DownloadSimple, MagnifyingGlass, SlidersHorizontal, Table, WarningCircle, GridFour } from "@phosphor-icons/react";
import { api, saveText } from "@/lib/api";
import CoverageMap from "./CoverageMap";
import Passage from "./Passage";
import "./Analysis.css";
import "./Workspace.css";

type Col = { key: string; label: string };
type CellT = { text: string; chunk_ids: number[]; items: string[] };
const DEFAULT_HIDDEN = new Set(["objective", "contributions"]);

export default function Matrix({ selected, onOpenGap, onOpenPaper }: { selected: number[]; onOpenGap: (id: number) => void; onOpenPaper: (id: number) => void }) {
  const [data, setData] = useState<any>(null);
  const [busy, setBusy] = useState(true);
  const [err, setErr] = useState("");
  const [view, setView] = useState<"literature" | "coverage">("literature");
  const [filter, setFilter] = useState("");
  const [hidden, setHidden] = useState<Set<string>>(DEFAULT_HIDDEN);
  const [chunk, setChunk] = useState<number | null>(null);
  const [gapRanks, setGapRanks] = useState<Record<number, number>>({});

  const load = useCallback(async () => {
    setBusy(true); setErr("");
    try {
      const [m, latest] = await Promise.all([api("/research-matrix", { body: { paper_ids: selected.length ? selected : null } }), api("/research-gaps/latest")]);
      setData(m);
      const ranks: Record<number, number> = {};
      (latest.run?.gaps || []).forEach((g: any, i: number) => { if (g.id) ranks[g.id] = i + 1; });
      setGapRanks(ranks);
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  }, [selected]);
  useEffect(() => { void load(); }, [load]);

  const cols: Col[] = (data?.columns || []).filter((c: Col) => !hidden.has(c.key));
  const rows = useMemo(() => (data?.rows || []).filter((r: any) => {
    if (!filter.trim()) return true;
    const hay = [r.title, r.year, ...(data?.columns || []).map((c: Col) => r[c.key]?.text)].join(" ").toLowerCase();
    return hay.includes(filter.toLowerCase());
  }), [data, filter]);
  const tagOf = useMemo(() => new Map<number, string>((data?.rows || []).map((r: any) => [r.paper_id, `P${(data.coverage.papers.findIndex((p: any) => p.paper_id === r.paper_id)) + 1}`] as [number, string])), [data]);

  function exportCsv() {
    const all: Col[] = data.columns;
    const esc = (v: any) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const header = ["Tag", "Title", "Year", "Authors", ...all.map((c) => c.label)];
    const lines = (data.rows as any[]).map((r) => [tagOf.get(r.paper_id), r.title, r.year, (r.authors || []).join("; "), ...all.map((c) => r[c.key]?.text)].map(esc).join(","));
    saveText([header.map(esc).join(","), ...lines].join("\n"), "research-matrix.csv", "text/csv");
  }

  const scope = selected.length ? `${selected.length} selected paper${selected.length === 1 ? "" : "s"}` : "all ready papers";
  return <div className="analysis-screen matrix-screen">
    <section className="analysis-controls" aria-label="Matrix settings">
      <div className="analysis-control-copy"><span className="analysis-eyebrow">Scope: {scope}</span>
        <p>{view === "literature" ? "One row per paper, one column per research dimension. Read across a row to understand a paper, or down a column to compare papers." : "Where methods meet datasets, and where they never have."}</p></div>
      <div className="ws-actions">
        <div className="analysis-segmented" role="group" aria-label="Matrix view">
          <button type="button" aria-pressed={view === "literature"} onClick={() => setView("literature")}><Table size={15} /> Literature matrix</button>
          <button type="button" aria-pressed={view === "coverage"} onClick={() => setView("coverage")}><GridFour size={15} /> Coverage map</button>
        </div>
        <button className="btn ghost small" onClick={() => void load()} disabled={busy}><ArrowsClockwise size={16} />Refresh</button>
      </div>
    </section>
    {err && <div className="err analysis-error" role="alert"><WarningCircle size={18} />{err}</div>}
    {busy && <div className="analysis-loading" role="status"><span className="analysis-loading-line" /><span className="analysis-loading-line" /><span className="analysis-loading-line" /><p>Building the matrix from extracted paper details…</p></div>}
    {!busy && data && data.rows.length === 0 && <div className="analysis-empty"><span className="analysis-empty-icon"><Table size={30} weight="light" /></span><h2>No processed papers in this scope</h2><p>Upload papers in the Library. Once they are ready, their problems, methods, datasets, results and limitations appear here side by side.</p></div>}

    {!busy && data && data.rows.length > 0 && view === "literature" && <section className="ws-panel" aria-labelledby="lit-heading">
      <div className="ws-panel-head">
        <div><span className="ws-eyebrow">Research matrix · literature</span><h2 id="lit-heading">Literature synthesis matrix</h2>
          <p className="ws-lede">The standard tool of a systematic review, filled in from your papers. Numbered buttons open the exact passage each value came from. Empty cells mean nothing was extracted, not that the paper lacks it.</p></div>
        <div className="ws-actions">
          <label className="ws-search"><MagnifyingGlass size={16} /><input type="search" placeholder="Filter rows" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter matrix rows" /></label>
          <details className="ws-columns"><summary className="btn ghost small"><SlidersHorizontal size={15} />Columns</summary>
            <div className="ws-columns-menu">{(data.columns as Col[]).map((c) => <label key={c.key}><input type="checkbox" checked={!hidden.has(c.key)} onChange={() => { const next = new Set(hidden); next.has(c.key) ? next.delete(c.key) : next.add(c.key); setHidden(next); }} />{c.label}</label>)}</div>
          </details>
          <button className="btn ghost small" onClick={exportCsv}><DownloadSimple size={15} />CSV</button>
        </div>
      </div>
      <div className="lit-scroll" tabIndex={0} role="region" aria-label="Literature matrix, scrollable">
        <table className="lit-table">
          <thead><tr><th scope="col" className="lit-paper-col">Paper</th>{cols.map((c) => <th scope="col" key={c.key}>{c.label}</th>)}</tr></thead>
          <tbody>{rows.map((r: any) => <tr key={r.paper_id}>
            <th scope="row" className="lit-paper-col">
              <span className="lit-tag">{tagOf.get(r.paper_id)}</span>
              <button type="button" className="lit-title" onClick={() => onOpenPaper(r.paper_id)}>{r.title}</button>
              <span className="lit-meta">{[(r.authors || [])[0] && `${r.authors[0]}${r.authors.length > 1 ? " et al." : ""}`, r.year].filter(Boolean).join(" · ") || "No metadata"}</span>
            </th>
            {cols.map((c) => <MatrixCell key={c.key} cell={r[c.key]} kind={c.key} onSource={setChunk} />)}
          </tr>)}
          {rows.length === 0 && <tr><td colSpan={cols.length + 1} className="ws-empty-inline">No rows match “{filter}”.</td></tr>}</tbody>
        </table>
      </div>
      <p className="ws-foot">{data.rows.length} papers · {cols.length} of {data.columns.length} columns shown · Click a title for the full extraction.</p>
    </section>}

    {!busy && data && data.rows.length > 0 && view === "coverage" && <>
      {!data.gap_run_id && <p className="analysis-notice">Run <b>Gaps</b> on this scope to mark ranked research gaps on the map. Open cells are shown either way.</p>}
      <CoverageMap coverage={data.coverage} gapRanks={gapRanks} onOpenGap={onOpenGap} />
    </>}
    {chunk !== null && <Passage chunkId={chunk} onClose={() => setChunk(null)} />}
  </div>;
}

function MatrixCell({ cell, kind, onSource }: { cell?: CellT; kind: string; onSource: (id: number) => void }) {
  if (!cell || !cell.text) return <td className="lit-missing"><span aria-label="Not extracted">—</span></td>;
  const chips = ["approach", "methods", "datasets", "metrics"].includes(kind);
  return <td>
    {chips ? <div className="lit-chips">{cell.items.map((x) => <span key={x} className={`lit-chip${kind === "approach" ? " is-proposed" : ""}`}>{x}</span>)}</div>
      : <p className={`lit-text${kind === "best_result" ? " is-result" : ""}`}>{cell.text}</p>}
    {cell.chunk_ids.length > 0 && <div className="lit-sources">{cell.chunk_ids.slice(0, 4).map((id, i) => <button key={id} type="button" className="analysis-source-number" onClick={() => onSource(id)} aria-label={`Open source ${i + 1}`}>{i + 1}</button>)}</div>}
  </td>;
}
