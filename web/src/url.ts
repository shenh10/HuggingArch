/** Shareable hash for the single-model Inference page. Keys match url-state.js. */

import { EMPTY_PARALLEL, type Parallel } from "./parallel";

/** Non-routed overlap features, in the backend's canonical order. */
export const OVERLAP_FEATURES = [
  "tp_allreduce", "cp_ulysses",
] as const;

export type OverlapFeature = (typeof OVERLAP_FEATURES)[number];

/** Parse a shareable feature list; `none` keeps an explicit empty selection. */
export function parseOverlapFeatures(text: string | undefined | null): OverlapFeature[] {
  if (text == null || text === "") return [...OVERLAP_FEATURES];
  if (text === "none") return [];
  const wanted = new Set(text.split(",").map((x) => x.trim()).filter(Boolean));
  return OVERLAP_FEATURES.filter((feature) => wanted.has(feature));
}

export type InferHash = {
  model: string;
  gpu: string;
  selection: string;
  framework: string;
  /** Routed-MoE overlap mode: none, sbo, tbo, or auto. */
  overlap: string;
  /** Non-routed overlap features, comma-separated; `none` means none. */
  overlap_features: string;
  in_tok: string;
  out_tok: string;
  frac: string;
  /** The two time floors, µs; empty leaves them to the server default. */
  comm_lat: string;
  launch_floor: string;
  tie_tp: string;
  tp_attn: string;
  tp_ffn: string;
  tp_moe: string;
  ep: string;
  cp: string;
  pp: string;
  dp_attn: string;
  dp_rep: string;
  cp_scheme: string;
  ep_load: string;
  dec: string;
  tp_attn_d: string;
  tp_ffn_d: string;
  tp_moe_d: string;
  ep_d: string;
  cp_d: string;
  pp_d: string;
  dp_attn_d: string;
  dp_rep_d: string;
  kv_bw: string;
  prefix_len: string;
  prefill_chunk: string;
  /** The decode step's batch, per GPU; empty = the card's KV-bound max. */
  dec_batch: string;
  spec_mode: string;
  spec_drafts: string;
  spec_alpha: string;
  spec_draft: string;
  include_aux: string;
  host_tables: string;
  kv_block: string;
};

const KEYS: (keyof InferHash)[] = [
  "model", "gpu", "selection", "framework", "overlap", "overlap_features", "kv_block",
  "in_tok", "out_tok", "frac", "comm_lat", "launch_floor", "tie_tp",
  "tp_attn", "tp_ffn", "tp_moe", "ep", "cp", "pp", "dp_attn", "dp_rep", "cp_scheme", "ep_load",
  "dec", "tp_attn_d", "tp_ffn_d", "tp_moe_d", "ep_d", "cp_d", "pp_d", "dp_attn_d", "dp_rep_d", "kv_bw",
  "prefix_len", "prefill_chunk", "dec_batch", "spec_mode", "spec_drafts", "spec_alpha", "spec_draft", "include_aux", "host_tables",
];

/** Keys older links carry that the page no longer writes. Read once so the
 *  page can load them in their saved meaning, then dropped on the next write.
 *  `spec_k` was the speculative verify window (drafted tokens + 1); it is now
 *  `spec_drafts`, the drafted tokens. `framework_version` named a framework
 *  binding's release; bindings are not versioned any more, so it is read and
 *  ignored. The precision keys predate precision profiles (`prec=`); they are
 *  not translated into a profile, only noticed (`RETIRED_PRECISION_KEYS`). */
export type RetiredInferHash = {
  spec_k: string;
  framework_version: string;
  kv_dtype: string;
  kv_gran: string;
  kv_scale: string;
  act_dtype: string;
  w_dtype: string;
  w_gran: string;
  w_scale: string;
  compute_dtype: string;
};

/** The Inference hash keys that carried precision before profiles. */
export const RETIRED_PRECISION_KEYS: (keyof RetiredInferHash)[] = [
  "kv_dtype", "kv_gran", "kv_scale", "act_dtype", "w_dtype", "w_gran", "w_scale", "compute_dtype",
];

const RETIRED_KEYS: (keyof RetiredInferHash)[] = ["spec_k", "framework_version", ...RETIRED_PRECISION_KEYS];

/** A deployment one page hands another: the card it was priced on, the
 *  context, the decode batch per GPU and the layout. The Scaling panel
 *  hands this to the Plan in process (its `ScalingApply` is this type);
 *  the Gallery is another page, so it hands it as a link. */
export type Deployment = {
  gpu?: string;
  /** Context, which the Inference page calls its input tokens. */
  seq?: number;
  /** The decode step's batch per GPU; absent leaves the card's KV-bound max. */
  batch?: number;
  par?: Parallel;
  /** How context parallelism shards, when `par.cp` is more than one. Not
   *  an axis of `Parallel`, and not a thing a page may leave to the other
   *  page's default: the two happen to agree on PCP today. */
  cpScheme?: string;
};

/** The axes of a deployment this link can state: `Parallel`'s eight and
 *  the CP scheme. A `ParallelConfig` has more (`dcp`,
 *  `sequence_parallel`, `world_degrees`, and whatever the next one is —
 *  its docstring says new kinds of splitting arrive without new fields),
 *  and a caller holding one of those must not hand it here: the link
 *  would quietly describe a different deployment. `linkableDeployment`
 *  is how a caller asks. */
const LINKABLE_AXES: readonly string[] = [
  ...Object.keys(EMPTY_PARALLEL), "cp_scheme",
];

/** Whether every axis a layout states is one this link can carry. An
 *  axis it cannot carry is fine at its identity — nothing to say — and
 *  a refusal otherwise, because the page that opens would fill it in
 *  with its own default under the clicked point's name. */
export function linkableDeployment(
  parallel: Record<string, unknown> | null | undefined,
): boolean {
  if (!parallel) return false;
  return Object.entries(parallel).every(([k, v]) => {
    if (LINKABLE_AXES.includes(k)) return true;
    // The engine's DSA index-cache default is the link's identity: the URL
    // does not carry the placement, so a non-default value would open a
    // different deployment under the clicked point's name.
    if (k === "dsa_indexer_cache") return v === "sharded";
    // Nothing to say: an unset degree, an off flag, an empty table.
    if (v == null || v === 1 || v === 0 || v === false || v === "") return true;
    return typeof v === "object" && Object.keys(v as object).length === 0;
  });
}

/** A link that opens the Inference page on one deployment of one model.
 *
 *  Every axis this link can state is written, including the ones that
 *  are 1: naming any of them is what tells the page the layout came from
 *  the link (`parChosen`), and a link that said nothing about an axis
 *  would let the page seed its own default deployment — a plan for a
 *  deployment other than the point that was clicked, under that point's
 *  name. An axis it cannot state is refused rather than dropped
 *  (`linkableDeployment`). `rest` is for what the sending page priced the point under
 *  besides the deployment (the floors, the output length, the
 *  speculative step), so the plan that opens is the point that was
 *  clicked and not a near neighbour of it. */
export function inferenceHref(
  model: string, d: Deployment, rest?: Partial<InferHash>,
): string {
  const par = d.par ?? EMPTY_PARALLEL;
  const hash: Partial<InferHash> = {
    model,
    ...(d.gpu ? { gpu: d.gpu } : {}),
    ...(d.seq ? { in_tok: String(d.seq) } : {}),
    ...(d.batch ? { dec_batch: String(d.batch) } : {}),
    ...(d.cpScheme ? { cp_scheme: d.cpScheme } : {}),
    tp_attn: String(par.tp_attention),
    tp_ffn: String(par.tp_dense_ffn),
    tp_moe: String(par.tp_moe_expert),
    ep: String(par.ep_moe),
    cp: String(par.cp),
    pp: String(par.pp),
    dp_attn: String(par.dp_attention),
    dp_rep: String(par.dp_replicas),
    ...rest,
  };
  const params = new URLSearchParams();
  // In the page's own key order, so two links to one deployment read the
  // same and a reader can compare them by eye. A key is written when it
  // has a value, which includes "0": a floor of zero is a floor a reader
  // chose, and dropping it as falsy would hand the page the server's
  // default instead.
  for (const k of KEYS) {
    const v = hash[k];
    if (v !== undefined && v !== "") params.set(k, v);
  }
  return `/inference.html#${params}`;
}

export function readHash(): Partial<InferHash & RetiredInferHash> {
  const raw = window.location.hash.replace(/^#/, "");
  const params = new URLSearchParams(raw);
  const out: Partial<InferHash & RetiredInferHash> = {};
  for (const k of [...KEYS, ...RETIRED_KEYS]) {
    const v = params.get(k);
    if (v != null && v !== "") out[k] = v;
  }
  return out;
}

/** Merge owned single-model keys. Unknown keys stay unless `then` takes them. */
export function mergeHash(existingHash: string, h: InferHash): string {
  const raw = existingHash.replace(/^#/, "");
  const params = new URLSearchParams(raw);
  for (const k of KEYS) {
    if (h[k]) params.set(k, h[k]);
    else params.delete(k);
  }
  for (const k of RETIRED_KEYS) params.delete(k);
  const next = params.toString();
  return next ? `#${next}` : "";
}

export function writeHash(h: InferHash, then?: (hash: string) => string) {
  let hash = mergeHash(window.location.hash, h);
  if (then) hash = then(hash);
  if (hash !== window.location.hash) {
    history.replaceState(null, "", `${window.location.pathname}${hash}`);
  }
}

/** A Playground compare column carried in the page URL: the block or
 *  component `name`, as model `model_id` runs it at its call `call` (either
 *  may be unnamed), a my-module `label` (`name~my:variant`), and the dims the
 *  column sets itself — a bound column's edits to its binding, or the whole
 *  parameterization of a labeled or unbound one. */
export type PlaygroundPick = {
  name: string;
  model_id: string | null;
  call: string | null;
  label?: string | null;
  dims?: Record<string, number>;
};

/** Everything a Playground comparison is shared by. Unset fields are the
 *  page's defaults and stay out of the URL. */
export type PlaygroundState = {
  picks: PlaygroundPick[];
  role?: string;
  batch?: number;
  seq?: number;
  /** The precision preset id; absent is as shipped. */
  prec?: string;
  gpu?: string;
  phase?: string;
};

// One `pick` per column: `name[~my:variant][@model_id[#call]][|dim=v,…]`.
function pickText(p: PlaygroundPick): string {
  let out = p.label ?? p.name;
  if (p.model_id) out += `@${p.model_id}${p.call ? `#${p.call}` : ""}`;
  const dims = Object.entries(p.dims ?? {}).sort(([a], [b]) => a.localeCompare(b));
  if (dims.length) out += `|${dims.map(([k, v]) => `${k}=${v}`).join(",")}`;
  return out;
}

function readPick(raw: string): PlaygroundPick | null {
  const bar = raw.indexOf("|");
  const head = bar < 0 ? raw : raw.slice(0, bar);
  const dims: Record<string, number> = {};
  if (bar >= 0) {
    for (const kv of raw.slice(bar + 1).split(",")) {
      const eq = kv.indexOf("=");
      const v = Number(kv.slice(eq + 1));
      if (eq <= 0 || !Number.isFinite(v)) return null;
      dims[kv.slice(0, eq)] = v;
    }
  }
  const at = head.indexOf("@");
  const ident = at < 0 ? head : head.slice(0, at);
  const site = at < 0 ? "" : head.slice(at + 1);
  const hash = site.lastIndexOf("#");
  const model_id = hash < 0 ? site : site.slice(0, hash);
  const call = hash < 0 ? "" : site.slice(hash + 1);
  const my = ident.indexOf("~my:");
  const name = my < 0 ? ident : ident.slice(0, my);
  if (!name || (at >= 0 && !model_id) || (hash >= 0 && !call) || my === ident.length - 4) return null;
  return { name, model_id: model_id || null, call: call || null,
           label: my < 0 ? null : ident, dims };
}

/** The Playground query string for `state` (with its leading `?`, or empty). */
export function playgroundSearch(state: PlaygroundState): string {
  const params = new URLSearchParams();
  for (const p of state.picks) params.append("pick", pickText(p));
  const { picks: _picks, ...rest } = state;
  for (const [k, v] of Object.entries(rest)) if (v != null && v !== "") params.set(k, String(v));
  const q = params.toString();
  return q ? `?${q}` : "";
}

/** `/playground.html?pick=…` opening module comparison on `picks`. */
export function playgroundCompareHref(picks: PlaygroundPick[]): string {
  return `/playground.html${playgroundSearch({ picks })}`;
}

/** The comparison a Playground URL's query string carries, and the `pick`
 *  values that do not parse (reported, not used). */
export function readPlaygroundState(search: string): PlaygroundState & { malformed: string[]; retiredPrecision: boolean } {
  const params = new URLSearchParams(search);
  const picks: PlaygroundPick[] = [];
  const malformed: string[] = [];
  for (const raw of params.getAll("pick")) {
    const p = readPick(raw);
    if (p) picks.push(p); else malformed.push(raw);
  }
  const num = (k: string) => {
    const v = Number(params.get(k));
    return params.get(k) && Number.isInteger(v) && v > 0 ? v : undefined;
  };
  const str = (k: string) => params.get(k) || undefined;
  // `kv_dtype` predates precision profiles: noticed, never translated.
  return { picks, malformed, role: str("role"), batch: num("batch"), seq: num("seq"),
           prec: str("prec"), gpu: str("gpu"), phase: str("phase"),
           retiredPrecision: params.has("kv_dtype") };
}
