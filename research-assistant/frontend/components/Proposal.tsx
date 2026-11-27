"use client";
import { useEffect, useState } from "react";
import { ArrowRight, Copy, DownloadSimple, FileText, Globe, WarningCircle } from "@phosphor-icons/react";
import { api, saveText } from "@/lib/api";
import Markdown from "./Markdown";
import { VERDICTS } from "./Gaps";
import "./Analysis.css";
import "./Workspace.css";

export default function Proposal({ gapId, setGapId, goGaps }: { gapId: number | null; setGapId: (id: number | null) => void; goGaps: () => void }) {
  const [run, setRun] = useState<any>(null);
  const [loaded, setLoaded] = useState(false);
  const [doc, setDoc] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [copied, setCopied] = useState(false);
  useEffect(() => { api("/research-gaps/latest").then((r) => setRun(r.run)).catch((e) => setErr(e.message)).finally(() => setLoaded(true)); }, []);
  useEffect(() => {
    if (!gapId) { setDoc(null); return; }
    let live = true; setBusy(true); setErr("");
    api(`/research-gaps/${gapId}/proposal`, { method: "POST" }).then((d) => { if (live) setDoc(d); }).catch((e) => { if (live) setErr(e.message); }).finally(() => { if (live) setBusy(false); });
    return () => { live = false; };
  }, [gapId]);
  const gaps = run?.gaps || [];
  const current = gaps.find((g: any) => g.id === gapId);

  if (loaded && !gaps.length) return <div className="analysis-empty"><span className="analysis-empty-icon"><FileText size={30} weight="light" /></span><h2>Start from a research gap</h2><p>A proposal is built around one gap: its research question, the papers that frame it, a methodology using the same datasets and metrics, and the risks your papers already report.</p><button className="btn" onClick={goGaps}>Find research gaps<ArrowRight size={16} /></button></div>;
  return <div className="analysis-screen proposal-screen">
    <section className="analysis-controls" aria-label="Proposal settings">
      <label className="ws-field proposal-pick">Research gap
        <select value={gapId ?? ""} onChange={(e) => setGapId(e.target.value ? Number(e.target.value) : null)}>
          <option value="">Choose a gap from your latest run…</option>
          {gaps.map((g: any, i: number) => <option key={g.id} value={g.id}>{i + 1}. {g.headline || g.description}{g.literature_check ? ` — ${VERDICTS[g.literature_check.verdict]?.label}` : ""}</option>)}
        </select>
      </label>
      {doc && <div className="ws-actions">
        <button className="btn ghost small" onClick={() => { void navigator.clipboard.writeText(doc.markdown).then(() => { setCopied(true); window.setTimeout(() => setCopied(false), 1500); }); }}><Copy size={15} />{copied ? "Copied" : "Copy"}</button>
        <button className="btn small" onClick={() => saveText(doc.markdown, "research-proposal.md", "text/markdown")}><DownloadSimple size={15} />Download .md</button>
      </div>}
    </section>
    {err && <div className="err analysis-error" role="alert"><WarningCircle size={18} />{err}</div>}
    {current && !current.literature_check && <p className="analysis-notice"><Globe size={15} /> This gap has not been checked against the wider literature yet. Check it in the Gaps tab first so Section 6 can tell you whether it is really open.</p>}
    {current?.literature_check?.verdict === "explored" && <p className="analysis-notice">The wider literature already covers this gap. The proposal can still be useful, but novelty needs a different angle.</p>}
    {busy && <div className="analysis-loading" role="status"><span className="analysis-loading-line" /><span className="analysis-loading-line" /><span className="analysis-loading-line" /><p>Drafting from the gap, its evidence and the surrounding papers…</p></div>}
    {!gapId && !busy && <div className="analysis-empty"><span className="analysis-empty-icon"><FileText size={30} weight="light" /></span><h2>Choose a gap to draft a proposal</h2><p>You get a problem statement, research question and hypotheses, background from your library, a methodology with baselines and metrics, supporting quotes, the wider-literature verdict, risks and references.</p></div>}
    {doc && !busy && <article className="analysis-reading-panel review-document"><div className="review-document-body"><Markdown>{doc.markdown}</Markdown></div>
      <footer className="review-document-footer"><span>Grounded draft · {doc.references} reference{doc.references === 1 ? "" : "s"} from your library</span><span>Paper tags such as [P1] refer to the reference list.</span></footer></article>}
  </div>;
}
