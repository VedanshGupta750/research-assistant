"use client";
import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Info, Star, X } from "@phosphor-icons/react";
import "./Workspace.css";

type Cell = { dataset: string; method: string; paper_ids: number[]; status: "studied" | "open" | "thin"; gap?: { id: number; score: number; headline?: string } };
type Grid = { problem: string | null; paper_ids: number[]; datasets: string[]; methods: string[]; dataset_counts: Record<string, number>; method_counts: Record<string, number>; cells: Cell[]; summary: { cells: number; studied: number; open: number; thin: number } };
export type Coverage = { papers: { paper_id: number; title: string; year?: number | null }[]; overall: Grid; problems: { name: string; paper_count: number }[]; by_problem: Record<string, Grid>; missing: { no_dataset: number[]; no_method: number[] }; min_support: number };
export type Focus = { problem?: string | null; dataset: string; method: string } | null;

const MAX_COLS = 12;
const MAX_ROWS = 14;

export default function CoverageMap({ coverage, gapRanks, onOpenGap, focus }: {
  coverage: Coverage; gapRanks?: Record<number, number>; onOpenGap?: (gapId: number) => void; focus?: Focus;
}) {
  const [scope, setScope] = useState<string>(coverage.problems.length === 1 ? coverage.problems[0].name : "");
  const [picked, setPicked] = useState<{ dataset: string; method: string } | null>(null);
  const [showAll, setShowAll] = useState(false);
  useEffect(() => {
    if (!focus) return;
    if (focus.problem && coverage.by_problem[focus.problem]) setScope(focus.problem);
    setPicked({ dataset: focus.dataset, method: focus.method }); setShowAll(true);
  }, [focus, coverage]);

  const grid = scope ? coverage.by_problem[scope] : coverage.overall;
  const index = useMemo(() => new Map(coverage.papers.map((p, i) => [p.paper_id, { ...p, tag: `P${i + 1}` }])), [coverage.papers]);
  const cellOf = useMemo(() => new Map((grid?.cells || []).map((c) => [`${c.dataset}\u0000${c.method}`, c])), [grid]);
  if (!grid) return null;
  const rows = showAll ? grid.datasets : grid.datasets.slice(0, MAX_ROWS);
  const cols = showAll ? grid.methods : grid.methods.slice(0, MAX_COLS);
  const maxCount = Math.max(1, ...grid.cells.map((c) => c.paper_ids.length));
  const pickedCell = picked ? cellOf.get(`${picked.dataset}\u0000${picked.method}`) : undefined;
  const { summary } = grid;
  const scopeLabel = scope || "all research problems";
  const missing = new Set([...coverage.missing.no_dataset, ...coverage.missing.no_method].filter((id) => grid.paper_ids.includes(id)));

  return <section className="ws-panel coverage" aria-labelledby="coverage-heading">
    <div className="ws-panel-head">
      <div>
        <span className="ws-eyebrow">Research matrix · coverage map</span>
        <h2 id="coverage-heading">Which methods have been tried on which datasets?</h2>
        <p className="ws-lede">Each row is a dataset and each column a method. A filled cell lists the papers that used that method on that dataset. An <b>open</b> cell means both are in use in this area, but never together. That is where research gaps come from.</p>
      </div>
      <label className="ws-field coverage-scope">Research problem
        <select value={scope} onChange={(e) => { setScope(e.target.value); setPicked(null); }}>
          <option value="">All problems ({coverage.papers.length} papers)</option>
          {coverage.problems.map((p) => <option key={p.name} value={p.name}>{p.name} ({p.paper_count})</option>)}
        </select>
      </label>
    </div>

    {grid.datasets.length === 0 || grid.methods.length === 0 ? <div className="ws-empty-inline">
      No datasets or methods were extracted for {scopeLabel}, so there is nothing to map yet. Open a paper in the Library to see what was extracted, or add papers that name their datasets and models.
    </div> : <>
      <div className="coverage-summary">
        <p><strong>{summary.studied}</strong> of {summary.cells} dataset–method combinations in {scopeLabel} have been studied. <strong>{summary.open}</strong> {summary.open === 1 ? "is" : "are"} open{summary.open ? ", where the dataset and the method are each used, just not together" : ""}.</p>
        <ul className="coverage-legend" aria-label="Legend">
          <li><i className="lg-studied" />Studied (darker = more papers)</li>
          <li><i className="lg-open" />Open combination</li>
          <li><i className="lg-gap"><Star size={10} weight="fill" /></i>Ranked research gap</li>
          <li><i className="lg-thin" />Too little data to say</li>
        </ul>
      </div>
      <div className="coverage-scroll" tabIndex={0} role="region" aria-label="Coverage matrix, scrollable">
        <table className="coverage-table">
          <caption className="sr-only">Datasets (rows) by methods (columns) for {scopeLabel}. Cells list paper tags.</caption>
          <thead><tr>
            <th scope="col" className="coverage-corner"><span>Dataset ↓</span><span>Method →</span></th>
            {cols.map((m) => <th scope="col" key={m}><span className="coverage-col">{m}</span><small>{grid.method_counts[m]} paper{grid.method_counts[m] === 1 ? "" : "s"}</small></th>)}
          </tr></thead>
          <tbody>{rows.map((d) => <tr key={d}>
            <th scope="row"><span>{d}</span><small>{grid.dataset_counts[d]} paper{grid.dataset_counts[d] === 1 ? "" : "s"}</small></th>
            {cols.map((m) => {
              const c = cellOf.get(`${d}\u0000${m}`)!;
              const isPicked = picked?.dataset === d && picked?.method === m;
              const level = c.paper_ids.length / maxCount > .66 ? 3 : c.paper_ids.length / maxCount > .33 ? 2 : 1;
              const label = c.status === "studied" ? `${c.paper_ids.length} paper${c.paper_ids.length === 1 ? "" : "s"} used ${m} on ${d}` : c.status === "open" ? `${m} has not been used on ${d}, although both are in use here` : `${m} on ${d}: not enough data`;
              return <td key={m}>
                <button type="button" className={`coverage-cell is-${c.status}${c.status === "studied" ? ` lvl-${level}` : ""}${c.gap ? " has-gap" : ""}${isPicked ? " is-picked" : ""}`}
                  onClick={() => setPicked(isPicked ? null : { dataset: d, method: m })} aria-pressed={isPicked} aria-label={label + (c.gap ? `. Ranked gap ${gapRanks?.[c.gap.id] ? `#${gapRanks[c.gap.id]}` : ""}` : "")} title={label}>
                  {c.status === "studied" ? <span className="coverage-tags">{c.paper_ids.slice(0, 3).map((id) => index.get(id)?.tag).join(" ")}{c.paper_ids.length > 3 ? ` +${c.paper_ids.length - 3}` : ""}</span>
                    : c.gap ? <span className="coverage-gap"><Star size={12} weight="fill" />Gap{gapRanks?.[c.gap.id] ? ` #${gapRanks[c.gap.id]}` : ""}</span>
                    : c.status === "open" ? <span>Open</span> : <span aria-hidden="true">·</span>}
                </button>
              </td>;
            })}
          </tr>)}</tbody>
        </table>
      </div>
      {(grid.datasets.length > MAX_ROWS || grid.methods.length > MAX_COLS) && <div className="coverage-more">
        <span>Showing {rows.length} of {grid.datasets.length} datasets and {cols.length} of {grid.methods.length} methods, most used first.</span>
        <button type="button" className="btn ghost small" onClick={() => setShowAll(!showAll)}>{showAll ? "Show most used only" : "Show everything"}</button>
      </div>}

      {pickedCell && <CellDetail cell={pickedCell} grid={grid} index={index} gapRank={pickedCell.gap ? gapRanks?.[pickedCell.gap.id] : undefined} onOpenGap={onOpenGap} onClose={() => setPicked(null)} />}
      {!pickedCell && <p className="coverage-hint"><Info size={15} />Select any cell to see the papers behind it and what an empty cell means.</p>}
    </>}

    <details className="coverage-key">
      <summary>Paper key ({grid.paper_ids.length} papers{missing.size ? `, ${missing.size} not on the map` : ""})</summary>
      <ol>{grid.paper_ids.map((id) => { const p = index.get(id); return p && <li key={id}><b>{p.tag}</b> {p.title}{p.year ? ` (${p.year})` : ""}{missing.has(id) ? <em> — no dataset or method extracted</em> : null}</li>; })}</ol>
    </details>
  </section>;
}

function CellDetail({ cell, grid, index, gapRank, onOpenGap, onClose }: {
  cell: Cell; grid: Grid; index: Map<number, { paper_id: number; title: string; year?: number | null; tag: string }>;
  gapRank?: number; onOpenGap?: (id: number) => void; onClose: () => void;
}) {
  const withDataset = grid.cells.filter((c) => c.dataset === cell.dataset).flatMap((c) => c.paper_ids);
  const withMethod = grid.cells.filter((c) => c.method === cell.method).flatMap((c) => c.paper_ids);
  const uniq = (ids: number[]) => Array.from(new Set(ids));
  const list = (ids: number[]) => <ul className="coverage-paper-list">{uniq(ids).map((id) => { const p = index.get(id); return p && <li key={id}><b>{p.tag}</b>{p.title}{p.year ? <span> · {p.year}</span> : null}</li>; })}</ul>;
  return <div className="coverage-detail" role="region" aria-label="Selected combination">
    <div className="coverage-detail-head">
      <div><span className="ws-eyebrow">{grid.problem || "All problems"}</span><h3>{cell.method} × {cell.dataset}</h3></div>
      <button type="button" className="icon-btn" onClick={onClose} aria-label="Close details"><X size={18} /></button>
    </div>
    {cell.status === "studied" && <>
      <p><b>Studied in {cell.paper_ids.length} paper{cell.paper_ids.length === 1 ? "" : "s"}.</b> These papers used {cell.method} on {cell.dataset}, so this combination is not a gap in your library.</p>
      {list(cell.paper_ids)}
    </>}
    {cell.status !== "studied" && <>
      <p><b>{cell.status === "open" ? "Open combination." : "Not enough data."}</b> No paper{grid.problem ? ` on ${grid.problem}` : ""} used {cell.method} on {cell.dataset}. {cell.status === "open"
        ? "Both are in use nearby, which makes the hole meaningful: someone has the data and someone has the method, but nobody has put them together."
        : "One of them is barely used here, so the empty cell says little on its own."}</p>
      <div className="coverage-detail-cols">
        <div><h4>Papers using {cell.dataset}</h4>{withDataset.length ? list(withDataset) : <p className="muted">None</p>}</div>
        <div><h4>Papers using {cell.method}</h4>{withMethod.length ? list(withMethod) : <p className="muted">None</p>}</div>
      </div>
    </>}
    {cell.gap && <div className="coverage-gap-callout">
      <Star size={18} weight="fill" />
      <div><b>Ranked research gap{gapRank ? ` #${gapRank}` : ""}</b> · score {cell.gap.score.toFixed(3)}<p>{cell.gap.headline}</p></div>
      {onOpenGap && <button type="button" className="btn small" onClick={() => onOpenGap(cell.gap!.id)}>Open gap <ArrowRight size={15} /></button>}
    </div>}
  </div>;
}
