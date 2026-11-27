export const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const token = {
  get: () => (typeof window === "undefined" ? "" : localStorage.getItem("ra_token") || ""),
  set: (t: string) => localStorage.setItem("ra_token", t),
  clear: () => localStorage.removeItem("ra_token"),
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) { super(message); this.status = status; }
}

/** Save text as a file in the browser. */
export function saveText(text: string, filename: string, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  const a = document.createElement("a"); a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Authenticated GET that returns plain text (exports). */
export async function apiText(path: string) {
  const t = token.get();
  const res = await fetch(`${API}${path}`, { headers: t ? { Authorization: `Bearer ${t}` } : {} });
  if (!res.ok) throw new ApiError(res.status, res.statusText);
  return res.text();
}

export async function api(path: string, opts: { method?: string; body?: any; form?: FormData; signal?: AbortSignal } = {}) {
  const headers: Record<string, string> = {};
  const t = token.get();
  if (t) headers["Authorization"] = `Bearer ${t}`;
  let body: any = undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(opts.body); }
  const res = await fetch(`${API}${path}`, { method: opts.method || (body ? "POST" : "GET"), headers, body, signal: opts.signal });
  if (!res.ok) {
    let msg = res.statusText;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new ApiError(res.status, msg);
  }
  return res.json();
}
