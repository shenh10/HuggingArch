import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { fetchJson, isAbort, type StillComputing } from "../api";
import { ComputeProgress } from "../ProgressBar";
import axes from "../gallery/axes.json";
import { fmtCompact, fmtSeqLabel } from "../format";
import { skuOf, type GpuItem } from "../gpu";
import { MultiPick, PICK_BOXED } from "../Picks";
import { parallelOf, type Parallel } from "../parallel";
import { inferenceHref, linkableDeployment } from "../url";
import { defaultPicked, foldBy, vendorsOf } from "../galleryPick";
import {
  FrontierChart,
  G_PALETTE,
  KvBarChart,
  ScatterChart,
  fmtYearMonth,
  parseReleaseDate,
  seriesForm,
  shortName,
  v1M,
  v256k,
  type FrontierPt,
  type FrontierTrack,
  type FrontierSeries,
  type KvBarRow,
  type LineSeries,
} from "./GalleryCharts";
import { CoverageTable, type FrontierMeasuredTrack } from "./GalleryCoverage";
import { AS_SHIPPED } from "../precision";
import type { FormulaFields } from "../tooltip";
import { SPEC_COUNT_LABELS } from "../speculative";
import { GALLERY_HASH_KEYS } from "../galleryHash";

type GpusResponse = { items?: GpuItem[] };

/** Several names as one label, their shared stem said once:
 *  `DeepSeek-R1 / V3 / V3.1`. The stem stops at a `-`, so a version is
 *  never cut in half. */
function jointName(names: string[]): string {
  if (names.length < 2) return names[0] ?? "";
  let stem = names[0];
  for (const n of names) while (!n.startsWith(stem)) stem = stem.slice(0, -1);
  stem = stem.slice(0, stem.lastIndexOf("-") + 1);
  return [names[0], ...names.slice(1).map((n) => n.slice(stem.length))].join(" / ");
}

type GalleryModel = {
  model_id: string;
  family?: string;
  attention_families?: string[];
  total_params?: number | null;
  active_params?: number | null;
  release_date?: string | null;
  /** One architecture at one set of sizes, as one digest
   *  (`arch_dims_fingerprint`): models that share it draw one curve, so the
   *  default selection checks one of them (`galleryPick`). */
  arch_identity?: string | null;
  error?: string | null;
  /** By leaderboard precision (`kv_precisions` id), then context: the
   *  cache as its formula (bytes are `result_bytes`). */
  kv_per_request?: Record<string, Record<string, FormulaFields>>;
  /** By leaderboard precision: what the cache is, as one digest — equal
   *  digests store the same cache. */
  kv_cache_identity?: Record<string, string>;
  /** By leaderboard precision: the cache's element dtypes, most bytes first. */
  kv_dtypes?: Record<string, string[]>;
};

/** `/gallery/models`: each model's own facts, no GPU or parallelism. */
type ModelFacts = { models?: GalleryModel[]; kv_title?: string; kv_precisions?: KvPrecision[]; errors_count?: number };

/** A precision the KV leaderboard can draw: a preset that sets only the cache. */
type KvPrecision = { id: string; label: string };

/** How one held card's frontier request is going. */
type PerfState =
  // Waiting its turn: the asks go out one card at a time, and a card
  // that has not been asked yet is not a card that is computing.
  | { phase: "queued" }
  | { phase: "loading"; progress?: { done: number; total: number }; jobsDone?: number }
  | { phase: "error"; message: string }
  | { phase: "ok" };

/** `/gallery/frontier`: each model's decode Pareto frontier by context, on
 *  one GPU type, over every layout up to `config.max_gpus` GPUs. */
type FrontierModel = {
  model_id: string;
  frontier?: Record<string, FrontierPt[]>;
  frontier_measured?: Record<string, FrontierPt[]>;
  /** The partial-measured frontier: measured ops measured, the rest at SOL. */
  frontier_partial?: Record<string, FrontierPt[]>;
  /** What each layout answered, and WHICH layout it was: the label a
   *  point carries is this list's key, and `parallel` is the deployment
   *  behind it. The label is one-way (it omits the axes that agree with
   *  convention), so a page that needs the layout reads it here rather
   *  than parsing the name. */
  layouts?: {
    layout: string; parallel?: Partial<Parallel>;
    points?: number; refused?: string; error?: string;
  }[];
  error?: string | null;
  /** Why the speculative view draws nothing for this model (no MTP draft). */
  draft_unavailable?: string | null;
  /** Under a speculative view: each layout whose step at that K failed to
   *  price, and why (its points are missing from the curve). */
  draft_errors?: { layout: string; draft_tokens: number; count_draft: boolean; error: string }[];
  /** Whether Kernel Bench rows were read for this view, and how much of
   *  each context's SOL frontier they cover. */
  measured_track?: FrontierMeasuredTrack;
};
type FrontierPayload = {
  config?: {
    gpu_sku?: string; max_gpus?: number; output_tokens?: number;
    overlap_mode?: "none" | "sbo" | "tbo";
    overlap_features?: string[];
  };
  seq_lens?: number[];
  models?: FrontierModel[];
};
/** The two time floors a frontier is priced under (µs): one link
 *  traversal's latency and the shortest one kernel launch takes. An absent
 *  one is the server's default. */
type Floors = { comm_latency_us?: number; launch_floor_us?: number };
/** Speculative decoding: K drafted tokens per step kept at acceptance rate α
 *  (`axes.draft_tokens` / `axes.acceptance_rates`), the step the target's
 *  verify alone or, with `countDraft`, the model's MTP draft's K forwards
 *  with it. Null is plain decode. */
type Draft = { k: number; alpha: number; countDraft: boolean } | null;
/** A loaded frontier and what it was asked under (`key`: GPU, floors and
 *  draft). */
type FrontierView = {
  gpuSku: string; key: string; draft: Draft; floors: Floors; data: FrontierPayload;
};
/** One held card's frontier: the last view that landed for it (kept, and
 *  marked stale, while another computes) and how its current ask is going.
 *  Several cards draw on one chart, so each is asked, drawn and failed on
 *  its own — `/gallery/frontier` prices one card a call. */
type CardFront = { view: FrontierView | null; state: PerfState };

function frontierKey(gpuSku: string, floors: Floors, draft: Draft): string {
  return JSON.stringify([gpuSku, floors.comm_latency_us ?? null, floors.launch_floor_us ?? null,
    draft?.k ?? null, draft?.alpha ?? null, draft?.countDraft ?? null]);
}

/** A non-negative number typed into a floor box, or undefined. */
function floorValue(text: string): number | undefined {
  const v = Number(text);
  return text.trim() !== "" && Number.isFinite(v) && v >= 0 ? v : undefined;
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** The most curves the chart can tell apart by colour: `G_PALETTE` has
 *  twenty, and the default selection takes no more MODELS than that. Held
 *  cards multiply it — each card is one more line per model, told apart by
 *  its line form rather than its colour (`seriesForm`). */
const LINE_MAX = 20;

/** `All` has a ceiling: one checked model is one curve, and past a hundred
 *  the legend eats the plot and the palette repeats several times over.
 *  What a reader means by "all of them" once the corpus outgrows the chart
 *  is the recent ones, so the cap takes the newest — not the biggest, which
 *  the default selection already stands for. */
const PICK_MAX = 100;

/** The held cards, in the one order the page deals line forms in: the
 *  axes' (`axes.gpus`). One function, because the order has two callers —
 *  a link naming its cards and the picker — and when they disagreed, a
 *  reader who touched the picker watched two cards swap line forms under
 *  a chart they were already reading. */
function heldCards(wanted: Iterable<string>, offered: readonly string[]): string[] {
  const set = new Set(wanted);
  return offered.filter((sku) => set.has(sku));
}

/** One pass over the models: those the chart places, grouped into a series
 *  per family, and those it cannot, each with the fact it is missing — so
 *  the count beside the title and the note under the chart are two halves
 *  of one answer, not two walks that can disagree. */
function seriesByFamily(
  models: GalleryModel[],
  point: (m: GalleryModel) => LineSeries["points"][number] | { missing: string },
  famColor: Record<string, string>,
): { series: LineSeries[]; placed: number; unplaced: { model: GalleryModel; missing: string }[] } {
  const byFam: Record<string, LineSeries> = {};
  const unplaced: { model: GalleryModel; missing: string }[] = [];
  let placed = 0;
  for (const m of models) {
    const p = point(m);
    if ("missing" in p) { unplaced.push({ model: m, missing: p.missing }); continue; }
    placed += 1;
    const fam = m.family || "other";
    (byFam[fam] ||= { key: fam, label: fam, color: famColor[fam] || "#888", points: [] }).points.push(p);
  }
  return { series: Object.keys(byFam).sort().map((k) => byFam[k]), placed, unplaced };
}

function Tabs({
  options, value, onChange, idPrefix,
}: {
  options: { key: string; label: string }[];
  value: string;
  onChange: (k: string) => void;
  idPrefix: string;
}) {
  return (
    <div className="inline-flex rounded-lg border border-gray-300 overflow-hidden text-xs">
      {options.map((o) => (
        <button
          key={o.key}
          id={`${idPrefix}-${o.key}`}
          type="button"
          className={`px-3 py-1.5 ${o.key === value ? "bg-gray-900 text-white" : "bg-white text-gray-600 hover:bg-gray-50"}`}
          onClick={() => onChange(o.key)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** The view a Gallery link carries: the frontier it shows — its cards
 *  (`gpu`, comma-separated; a link from before the chart drew several
 *  names one), its
 *  decode context, its KV precision and its draft (`k`, `alpha`; absent is
 *  plain decode). Written as the view changes (`replaceState`), read once
 *  at load; a value the page does not offer falls back to its default. */
type GalleryHash = Partial<Record<(typeof GALLERY_HASH_KEYS)[number], string>>;

function readGalleryHash(): GalleryHash {
  const params = new URLSearchParams(window.location.hash.replace(/^#/, ""));
  const out: GalleryHash = {};
  for (const k of GALLERY_HASH_KEYS) {
    const v = params.get(k);
    if (v) out[k] = v;
  }
  return out;
}

function writeGalleryHash(h: GalleryHash) {
  const params = new URLSearchParams(window.location.hash.replace(/^#/, ""));
  for (const k of GALLERY_HASH_KEYS) {
    if (h[k]) params.set(k, h[k]!);
    else params.delete(k);
  }
  const next = params.toString();
  const hash = next ? `#${next}` : "";
  if (hash !== window.location.hash) {
    history.replaceState(null, "", `${window.location.pathname}${window.location.search}${hash}`);
  }
}

/** `raw` as one of `options` (a number), or `fallback`. */
function pickNumber(raw: string | undefined, options: readonly number[], fallback: number): number {
  const n = Number(raw);
  return raw !== undefined && options.includes(n) ? n : fallback;
}

export function Gallery() {
  const navigate = useNavigate();
  const [inbound] = useState(readGalleryHash);
  // The cards the chart draws, in the picker's order (`axes.gpus`). One by
  // default; a reader holding several compares them in one set of axes.
  const [gpuSkus, setGpuSkus] = useState<string[]>([]);
  const [gpus, setGpus] = useState<GpuItem[]>([]);
  const [gpusLoading, setGpusLoading] = useState(true);
  const [gpuError, setGpuError] = useState<string | null>(null);
  // The models' own facts (timeline, filters, model list, KV) — served
  // without a sweep, so they show while the decode frontier computes.
  const [facts, setFacts] = useState<ModelFacts | null>(null);
  const [factsError, setFactsError] = useState<string | null>(null);
  const [factsTry, setFactsTry] = useState(0);
  // How far the server got computing the model facts, while it says so.
  const [factsProgress, setFactsProgress] = useState<{ done: number; total: number } | undefined>(undefined);
  // The vendors the list offers, as the backend declares the default
  // (`sweep_grid.GALLERY_LANDING_VENDORS`): the three frontier labs, with
  // every other vendor one tick away. Null until the facts name them, so
  // the declaration is checked against what the corpus actually ships.
  const [vendors, setVendors] = useState<string[] | null>(null);
  // The decode frontier's context tab (a `seq_lens` entry, as a string),
  // and each held card's last frontier, kept (and marked stale) while
  // another view computes or fails.
  const [decCtx, setDecCtx] = useState(inbound.ctx && /^\d+$/.test(inbound.ctx) ? inbound.ctx : "1024");
  const [cards, setCards] = useState<Record<string, CardFront>>({});
  const [frontTry, setFrontTry] = useState(0);
  const [kvPrec, setKvPrec] = useState(inbound.kv || AS_SHIPPED);
  // The per-model checkbox pick; null is "the reader has not picked",
  // which draws the default selection (`galleryPick.defaultPicked`).
  const [picked, setPicked] = useState<Record<string, boolean> | null>(null);
  // The models the frontier should price first: those on the chart (the
  // checked ones, or the default one-per-architecture pick). Sent with
  // every ask, so a model checked while a view computes jumps the
  // server's queue.
  const priorityRef = useRef<string[]>([]);
  // The floors the frontier is asked under: the server's defaults
  // (`/inference/defaults`) until edited; null until they are known. An
  // edit applies on blur / Enter, not per keystroke — each point's step is
  // cached as a function of both floors, so a new value is a read of the
  // same cached entries, not a new walk.
  const [floors, setFloors] = useState<Floors | null>(null);
  const [floorDraft, setFloorDraft] = useState({ comm: "", launch: "" });
  // Speculative decoding: off, or K and α from the page's pickers. The
  // entry the warm builds holds every point's step at every K (one walk of
  // each layout, every K read off it), so a K or α is a read of the same
  // cached entry as the plain frontier.
  const [partialOn, setPartialOn] = useState(false);
  const [specOn, setSpecOn] = useState(inbound.k !== undefined
    && axes.draft_tokens.includes(Number(inbound.k)));
  const [specK, setSpecK] = useState(pickNumber(inbound.k, axes.draft_tokens, axes.draft_tokens[0]));
  const [specAlpha, setSpecAlpha] = useState(
    pickNumber(inbound.alpha, axes.acceptance_rates, axes.acceptance_default));
  // A link from before the two counts drew the draft's (the one it had).
  const [specCountDraft, setSpecCountDraft] = useState(
    inbound.k !== undefined && inbound.count !== "target");
  const draft: Draft = useMemo(
    () => (specOn ? { k: specK, alpha: specAlpha, countDraft: specCountDraft } : null),
    [specOn, specK, specAlpha, specCountDraft]);

  useEffect(() => {
    fetchJson<{ comm_latency_us?: number; launch_floor_us?: number }>("/inference/defaults")
      .then((d) => {
        setFloors({ comm_latency_us: d.comm_latency_us, launch_floor_us: d.launch_floor_us });
        setFloorDraft({ comm: String(d.comm_latency_us ?? ""), launch: String(d.launch_floor_us ?? "") });
      })
      // Without them the server's own defaults price the frontier.
      .catch(() => setFloors({}));
  }, []);

  const applyFloors = () => {
    const next: Floors = {
      comm_latency_us: floorValue(floorDraft.comm),
      launch_floor_us: floorValue(floorDraft.launch),
    };
    if (floors && frontierKey("", next, null) === frontierKey("", floors, null)) return;
    setFloors(next);
  };

  useEffect(() => {
    fetchJson<GpusResponse>("/inference/gpus")
      .then((j) => {
        // The gallery's GPUs are its own series (`axes.gpus`); the frontier
        // route refuses another.
        const items = (j.items || []).filter((g) => axes.gpus.includes(skuOf(g)));
        const skus = items.map(skuOf);
        setGpus(items);
        // A link names its cards (one, before the chart drew several);
        // then the landing card, then whatever the list has. Through
        // `heldCards`, so a link's cards are in the picker's order from
        // the first frame and no line form moves when it is next touched.
        const offered = axes.gpus.filter((sku) => skus.includes(sku));
        const linked = heldCards((inbound.gpu || "").split(","), offered);
        const held = linked.length ? linked
          : offered.includes(axes.landing_gpu) ? [axes.landing_gpu]
            : offered.slice(0, 1);
        setGpuSkus(held);
        setGpuError(skus.length ? null : "the GPU list is empty");
      })
      .catch((e) => {
        setGpus([]);
        setGpuSkus([]);
        setGpuError(errorText(e));
      })
      .finally(() => setGpusLoading(false));
  }, []);

  // The view on screen, in the link — once the card is known, so a link is
  // never rewritten to the empty card of a page still loading.
  useEffect(() => {
    if (!gpuSkus.length) return;
    writeGalleryHash({
      gpu: gpuSkus.join(","), ctx: decCtx,
      kv: kvPrec === AS_SHIPPED ? undefined : kvPrec,
      ...(specOn ? { k: String(specK), alpha: String(specAlpha),
        count: specCountDraft ? "draft" : "target" } : {}),
    });
  }, [gpuSkus, decCtx, kvPrec, specOn, specK, specAlpha, specCountDraft]);

  useEffect(() => {
    const ctrl = new AbortController();
    setFactsError(null);
    fetchJson<ModelFacts>("/gallery/models", { signal: ctrl.signal },
      (info: StillComputing) => setFactsProgress(info.progress))
      .then((body) => setFacts(body))
      .catch((e) => {
        if (!isAbort(e)) setFactsError(errorText(e));
      });
    return () => ctrl.abort();
  }, [factsTry]);

  // The decode frontier spans every layout it prices, so it follows the
  // card alone — one ask per held card, because the route prices one card a
  // call (the server shares a walk across a card class, so a sibling card
  // is a restamp and not a second sweep). Each ask draws into its own slot
  // as its models land, and a card already drawn under this view is not
  // asked again when another card joins it: holding a second card leaves
  // the first one's curves on the chart. No deadline of our own: `fetchJson`
  // keeps asking while the server says it is still computing, and gives up
  // after its window.
  /** What one held card's ask is doing, under which view (`key`). One
   *  slot per card, and the slot — not the card — is the ask's identity:
   *  an aborted ask can still run a callback (`fetchJson` sees its signal
   *  at the next fetch, not mid-parse) after its replacement registered,
   *  and a callback that wrote by card alone would put its answer, and
   *  its "finished", into the live ask's place. */
  type AskSlot = {
    key: string;
    phase: "queued" | "flight" | "settled";
    ctrl?: AbortController;
  };
  const asks = useRef<Map<string, AskSlot>>(new Map());
  // Every ask drops when the page does.
  useEffect(() => () => {
    asks.current.forEach((a) => a.ctrl?.abort());
    asks.current.clear();
  }, []);
  // Bumped when an ask settles, so the one effect below — the only place
  // that starts an ask, and so the only place that reads the current
  // view — comes back for the next card.
  const [pump, setPump] = useState(0);
  useEffect(() => {
    if (!gpuSkus.length || floors === null) return;
    const askKey = (sku: string) => `${frontierKey(sku, floors, draft)}#${frontTry}`;
    const held = new Set(gpuSkus);
    // Slots the reader has moved past: the card is gone, or the view it
    // was taken under is not the view on screen.
    for (const [sku, slot] of [...asks.current]) {
      if (held.has(sku) && slot.key === askKey(sku)) continue;
      slot.ctrl?.abort();
      asks.current.delete(sku);
    }
    for (const sku of gpuSkus) {
      if (asks.current.get(sku)?.key === askKey(sku)) continue;
      asks.current.set(sku, { key: askKey(sku), phase: "queued" });
    }
    setCards((prev) => {
      const same = gpuSkus.length === Object.keys(prev).length
        && gpuSkus.every((sku) => sku in prev);
      if (same) return prev;
      const out: Record<string, CardFront> = {};
      for (const sku of gpuSkus) {
        out[sku] = prev[sku] ?? { view: null, state: { phase: "queued" } };
      }
      return out;
    });

    const ask = (sku: string, slot: AskSlot) => {
      const key = frontierKey(sku, floors, draft);
      const ctrl = new AbortController();
      slot.ctrl = ctrl;
      slot.phase = "flight";
      const mine = () => asks.current.get(sku) === slot;
      const write = (state: PerfState, view?: FrontierView) => setCards((prev) => ({
        ...prev,
        [sku]: { view: view ?? prev[sku]?.view ?? null, state },
      }));
      /** Write only while this is still the card's ask. */
      const at = (state: PerfState, view?: FrontierView) => {
        if (mine()) write(state, view);
      };
      /** This ask is over; the card behind it can go. */
      const settle = (state: PerfState, view?: FrontierView) => {
        if (!mine()) return;
        slot.phase = "settled";
        write(state, view);
        setPump((n) => n + 1);
      };
      at({ phase: "loading" });
      const query: Record<string, string> = { gpu_sku: sku };
      if (floors.comm_latency_us !== undefined) query.comm_latency_us = String(floors.comm_latency_us);
      if (floors.launch_floor_us !== undefined) query.launch_floor_us = String(floors.launch_floor_us);
      if (draft) {
        query.draft_tokens = String(draft.k);
        query.acceptance_rate = String(draft.alpha);
        if (draft.countDraft) query.speculative_draft = "recursive";
      }
      // The models the server published so far for this view, drawn as they
      // land; the cursor tells the server which it need not send again.
      const cursor = { tag: 0, count: 0 };
      let arrived: FrontierModel[] = [];
      const url = () => {
        const q = new URLSearchParams(query);
        if (priorityRef.current.length) q.set("priority", priorityRef.current.join(","));
        if (cursor.tag) {
          q.set("have_tag", String(cursor.tag));
          q.set("have", String(cursor.count));
        }
        return `/gallery/frontier?${q}`;
      };
      /** The answer says which card it priced. Drawing another card's
       *  numbers under this one's name is the one failure this page could
       *  not see, so the mismatch is an error, not a curve. */
      const served = (data: FrontierPayload): FrontierPayload => {
        const card = data.config?.gpu_sku;
        if (card && card !== sku) {
          throw new Error(`asked ${sku}, the frontier answered ${card}`);
        }
        return data;
      };
      fetchJson<FrontierPayload>(url, { signal: ctrl.signal }, (info: StillComputing) => {
          const part = info.partial;
          if (part) {
            if (part.tag !== cursor.tag) arrived = [];
            const updates = part.items as FrontierModel[];
            // A measured update replaces the model's SOL partial by id;
            // items are a stream of current values, not append-only rows.
            const byId = new Map(arrived.map((m) => [m.model_id, m]));
            updates.forEach((m) => byId.set(m.model_id, m));
            arrived = [...byId.values()];
            cursor.tag = part.tag;
            cursor.count = part.count;
            if (part.head) {
              const head = served(part.head as FrontierPayload);
              at({ phase: "loading", progress: info.progress, jobsDone: info.jobsDone },
                { gpuSku: sku, key, draft, floors, data: { ...head, models: arrived } });
              return;
            }
          }
          at({ phase: "loading", progress: info.progress, jobsDone: info.jobsDone });
        })
        .then((body) => {
          settle({ phase: "ok" }, { gpuSku: sku, key, draft, floors, data: served(body) });
        })
        .catch((e) => {
          // Our own abort always drops the slot first (the prune loop
          // aborts and deletes in one tick), so a slot still ours here
          // means the abort came from somewhere else — a navigation, the
          // browser reclaiming a connection. Treating that as "ours" and
          // returning would leave the slot in flight for good, and with
          // the asks serialised that strands every card behind it.
          if (isAbort(e)) {
            if (mine()) settle({ phase: "error", message: "the request was aborted" });
            return;
          }
          settle({ phase: "error", message: errorText(e) });
        });
    };

    // One card at a time, the card on screen first. A cold card is a
    // full-corpus sweep that can run for an hour, and every ask gives up
    // after its own quiet window — every held card at once would leave all
    // but one waiting behind the compute pool, watching no progress, and
    // failing as "still computing" for no reason of their own.
    if (![...asks.current.values()].some((slot) => slot.phase === "flight")) {
      const next = gpuSkus.find((sku) => asks.current.get(sku)?.phase === "queued");
      if (next !== undefined) ask(next, asks.current.get(next) as AskSlot);
    }
  }, [gpuSkus, floors, draft, frontTry, pump]);

  const factModels = facts?.models;
  const allOk = useMemo(() => (factModels || []).filter((m) => !m.error), [factModels]);
  const famColor = useMemo(() => {
    const fams = [...new Set(allOk.map((m) => m.family || "other"))].sort();
    const out: Record<string, string> = {};
    fams.forEach((f, i) => { out[f] = G_PALETTE[i % G_PALETTE.length]; });
    return out;
  }, [allOk]);

  // Which vendors the corpus has, and which of them the page opens on.
  // The default is the backend's declaration, taken as it is: a vendor
  // named there and not shipped is refused where the axes are written
  // (`gallery_axes._landing_vendors`), so the page has no case for it and
  // an empty hold means one thing only — the reader cleared the filter.
  const allVendors = useMemo(() => vendorsOf(allOk), [allOk]);
  const landingVendors = axes.landing_vendors as string[];
  useEffect(() => {
    if (vendors == null && allVendors.length) setVendors(landingVendors);
  }, [vendors, allVendors, landingVendors]);
  const heldVendors = vendors ?? landingVendors;

  // Whose models the page offers. Size and sparsity used to be filtered
  // here too, which made this a second entrance to "which models are in
  // the charts" — the one the Models picker below already is: a model
  // checked there vanished from the charts when a range excluded it, with
  // nothing on screen saying so. The vendor hold stays because it is the
  // landing declaration, not a reader's selection.
  const filtered = useMemo(() => {
    const held = new Set(heldVendors);
    return allOk.filter((m) => !held.size || held.has(m.family || "other"));
  }, [allOk, heldVendors]);

  // Newest-first is what the `All` cap keeps; undated models come last, as
  // they do on the timeline, which cannot place them either.
  const newestFirst = useMemo(
    () => [...filtered].sort((a, b) => (parseReleaseDate(b.release_date) ?? -Infinity)
      - (parseReleaseDate(a.release_date) ?? -Infinity)),
    [filtered],
  );
  // Biggest-first order drives both the default Performance selection and
  // the checkbox bar.
  const sortedFiltered = useMemo(
    () => [...filtered].sort((a, b) => (b.total_params || 0) - (a.total_params || 0)),
    [filtered],
  );

  // Checked nothing yet: one checkpoint per architecture out of what the
  // filters left (`galleryPick`), biggest first — three names over one
  // curve are one line, and the vendor filter above decides whose.
  const perfModels = useMemo(() => {
    if (picked == null) return defaultPicked(sortedFiltered, LINE_MAX);
    return sortedFiltered.filter((m) => picked[m.model_id]);
  }, [sortedFiltered, picked]);
  const perfSet = useMemo(() => new Set(perfModels.map((m) => m.model_id)), [perfModels]);
  useEffect(() => {
    priorityRef.current = perfModels.map((m) => m.model_id);
  }, [perfModels]);
  // One colour per plotted line: the palette is dealt over the checked
  // models (sorted by id, so a model keeps its colour while others toggle
  // around it as far as the order allows), not over all sixty — dealt over
  // all, twenty plotted lines repeated colours. Unchecked chips are grey.
  const modelColor = useMemo(() => {
    const out: Record<string, string> = {};
    perfModels.map((m) => m.model_id).sort().forEach((id, i) => {
      out[id] = G_PALETTE[i % G_PALETTE.length];
    });
    return out;
  }, [perfModels]);

  const toggleModel = (id: string) => {
    const cur = new Set(perfSet);
    if (cur.has(id)) cur.delete(id);
    else cur.add(id);
    const next: Record<string, boolean> = {};
    cur.forEach((x) => { next[x] = true; });
    setPicked(next);
  };

  // Vendor two-level pick: groups in biggest-model-first order (the family's
  // largest member's rank), models inside a group keep the params-desc order.
  const byFamily = useMemo(() => {
    const groups = new Map<string, typeof sortedFiltered>();
    sortedFiltered.forEach((m) => {
      const fam = m.family || "other";
      if (!groups.has(fam)) groups.set(fam, []);
      groups.get(fam)!.push(m);
    });
    return [...groups.entries()].map(([fam, models]) => ({ fam, models }));
  }, [sortedFiltered]);

  const toggleFamily = (ids: string[]) => {
    const cur = new Set(perfSet);
    if (ids.every((id) => cur.has(id))) {
      ids.forEach((id) => cur.delete(id));
      // Same invariant as the per-model guard: at least one model stays on.
      if (!cur.size && ids.length) cur.add(ids[0]);
    } else {
      ids.forEach((id) => cur.add(id));
    }
    const next: Record<string, boolean> = {};
    cur.forEach((x) => { next[x] = true; });
    setPicked(next);
  };

  // The timeline draws the whole corpus: it is the landscape the filters
  // and the picker choose from, so it must not shrink with their choice.
  // Its bubble scale therefore normalises over the corpus too.
  const maxActive = Math.max(...allOk.map((m) => m.active_params || 0), 1);
  // symbolSize is a diameter; keeping it proportional to sqrt(active) makes
  // bubble AREA proportional to activated parameters, the honest 2-D encoding.
  const activeBubble = (active: number) => 7 + 21 * Math.sqrt(active / maxActive);

  const timeline = seriesByFamily(allOk, (m) => {
    const x = parseReleaseDate(m.release_date);
    const total = m.total_params || 0;
    const active = m.active_params || 0;
    if (x == null) return { missing: "no release date on record" };
    if (!total || !active) return { missing: "no parameter counts on record" };
    return {
      x,
      y: total,
      // The name only: the bubble sits at TOTAL params, so an active count
      // beside it read as that height. Active is the bubble's area and the
      // tooltip's.
      label: shortName(m.model_id),
      tip: `${m.release_date} · ${fmtCompact(total)} total · ${fmtCompact(active)} active · ${(
        (active / total) * 100
      ).toFixed(1)}% active`,
      attention: m.attention_families,
      size: activeBubble(active),
      full: m.model_id,
    };
  }, famColor);

  // What the timeline could not place, one line per reason.
  const unplacedNotes = [...new Set(timeline.unplaced.map((u) => u.missing))].map((missing) => ({
    missing,
    names: timeline.unplaced.filter((u) => u.missing === missing).map((u) => shortName(u.model.model_id)),
  }));

  // KV leaderboard rows — the checked (Performance) models with a value at
  // either context, sorted small → large: primarily by 1M, then by 256K.
  // Checkpoints of one family whose caches are the same
  // (`kv_cache_identity`, eval's) are one row: the chart cannot tell them
  // apart, so it names them together instead of drawing one bar per name.
  const kvRows: KvBarRow[] = useMemo(() => {
    // The same fold the default selection uses (`galleryPick.foldBy`),
    // asked for another digest: here what the cache IS, there what the
    // architecture is.
    return foldBy(perfModels, (m) => {
      const identity = m.kv_cache_identity?.[kvPrec];
      return identity ? `${m.family ?? ""}\u0000${identity}` : null;
    })
      .map((ms) => {
        const m = ms[0];
        return {
          key: m.model_id,
          label: jointName(ms.map((x) => shortName(x.model_id))),
          full: ms.map((x) => x.model_id).join(", "),
          f256k: m.kv_per_request?.[kvPrec]?.["262144"] ?? null,
          f1M: m.kv_per_request?.[kvPrec]?.["1048576"] ?? null,
          // As shipped, each model's own cache dtype; under a preset every
          // row is the preset's, which the switcher already says.
          dtypes: kvPrec === AS_SHIPPED ? m.kv_dtypes?.[kvPrec] : undefined,
        };
      })
      .filter((r) => (v1M(r) ?? 0) > 0 || (v256k(r) ?? 0) > 0)
      .sort((a, b) => ((v1M(a) ?? Infinity) - (v1M(b) ?? Infinity)) || ((v256k(a) ?? Infinity) - (v256k(b) ?? Infinity)));
  }, [perfModels, kvPrec]);
  const kvPrecisions = facts?.kv_precisions ?? [];
  // The cards the picker offers, in the order the axes declare them, so
  // the line forms a reader learns stay put as cards are held and dropped.
  const cardOptions = useMemo(
    () => axes.gpus.filter((sku) => gpus.some((g) => skuOf(g) === sku)),
    [gpus],
  );

  // The held cards that have something to draw, and each one's models.
  const loaded = useMemo(
    () => gpuSkus.map((sku) => ({ sku, view: cards[sku]?.view ?? null }))
      .filter((c): c is { sku: string; view: FrontierView } => c.view != null),
    [gpuSkus, cards],
  );
  const manyCards = gpuSkus.length > 1;
  // Several cards share the chart: the MODEL keeps the colour — the page's
  // subject is the model, and a card joining must not re-colour the curves
  // already read — and the card takes the line's form (`seriesForm`). With
  // one card held there is nothing to tell apart, so the form is the
  // chart's own default.
  // Dealt by the card's place in the DECLARED list, not its place among
  // the cards held right now: a reader who adds a second card must not
  // watch the first one's line change dash under a chart they are already
  // reading, and a link's dashes have to mean the same thing tomorrow.
  const cardForm = useMemo(() => {
    const out: Record<string, { lineType: "solid" | "dashed" | "dotted"; symbol: string }> = {};
    for (const sku of gpuSkus) {
      // `axes.gpus`, not the cards the sheet currently offers: a card
      // missing from `/inference/gpus` for a day must not shift the dash
      // of every card after it. A held card is always a declared one
      // (`heldCards` filters by them), so a card with no place here gets
      // no form rather than silently sharing the first card's.
      const place = (axes.gpus as string[]).indexOf(sku);
      if (place >= 0) out[sku] = seriesForm(place);
    }
    return out;
  }, [gpuSkus]);
  // Under a view that counts the draft, models with no MTP draft are not
  // drawn: they are listed under the chart instead. Having a draft is a
  // fact of the model, not of the card, so any loaded card answers it.
  const noDraft = useMemo(() => {
    const out = new Set<string>();
    for (const { view } of loaded) {
      if (!view.draft?.countDraft) continue;
      (view.data.models || []).filter((m) => m.draft_unavailable)
        .forEach((m) => out.add(m.model_id));
    }
    return out;
  }, [loaded]);
  /** One drawn curve: a checked model on a held card. */
  type Curve = {
    sku: string;
    modelId: string;
    entry: FrontierModel | undefined;
    /** The view this curve was read off — what the points were priced
     *  under, which is not what the page holds NOW: a card whose ask is
     *  still out keeps its old curves on screen (`staleCards`), and they
     *  stay clickable. */
    view: FrontierView;
    series: FrontierSeries;
  };
  const curves: Curve[] = useMemo(() => {
    const out: Curve[] = [];
    for (const { sku, view } of loaded) {
      const byId = new Map((view.data.models || []).map((m) => [m.model_id, m]));
      for (const m of perfModels) {
        if (noDraft.has(m.model_id)) continue;
        const entry = byId.get(m.model_id);
        const points = entry?.frontier?.[decCtx] || [];
        if (!points.length) continue;
        out.push({
          sku, modelId: m.model_id, entry, view,
          series: {
            // (model, card), always: a curve must not change identity
            // because another card joined — what is pinned on the chart
            // and expanded in the coverage table is keyed by it.
            key: `${m.model_id}\u0000${sku}`,
            label: manyCards ? `${shortName(m.model_id)} · ${sku}` : shortName(m.model_id),
            full: manyCards ? `${m.model_id} on ${sku}` : m.model_id,
            color: modelColor[m.model_id] || "#888",
            points,
            measured: entry?.frontier_measured?.[decCtx] || [],
            partial: partialOn ? entry?.frontier_partial?.[decCtx] || [] : [],
            ...(manyCards ? cardForm[sku] : {}),
          },
        });
      }
    }
    return out;
  }, [loaded, perfModels, modelColor, decCtx, noDraft, partialOn, manyCards, cardForm]);
  const frontierSeries = useMemo(() => curves.map((c) => c.series), [curves]);

  // What the page says while a part of it is not there yet, or failed.
  const retryFacts = (
    <button id="g-facts-retry" type="button" className="ml-2 px-2 py-0.5 border border-gray-300 rounded text-gray-700 bg-white hover:bg-gray-50" onClick={() => setFactsTry((n) => n + 1)}>Retry</button>
  );
  // A cold page has two computes in flight — the model facts and the decode
  // frontier — but draws only one progress bar: the banner under the title.
  // Every waiting card says so in plain text instead. A bar per card meant
  // bars of different widths sliding out of step all over the page.
  const factsComputing = !factModels && !factsError;
  const factsEmpty = factsError && !factModels
    ? <span>Could not load the model list: {factsError}{retryFacts}</span>
    : (factModels ? undefined : <span id="g-models-waiting">Loading models…</span>);

  // Facts of the sweep grid, not of a card: every card prices the same
  // contexts under the same layout bound. Read off the cards that landed
  // and checked against each other rather than taken from whichever one
  // happens to be first — a reader comparing cards must not be shown one
  // card's grid under another's name (`g-card-disagreement` says so).
  const shared = useMemo(() => {
    const seqs = loaded.map((c) => JSON.stringify(c.view.data.seq_lens || []));
    const caps = loaded.map((c) => c.view.data.config?.max_gpus ?? null);
    return {
      seq_lens: (loaded[0]?.view.data.seq_lens || []) as number[],
      maxGpus: caps[0] ?? undefined,
      disagree: new Set(seqs).size > 1 || new Set(caps).size > 1,
    };
  }, [loaded]);
  const frontSeq = shared.seq_lens;
  const decodeTabs = frontSeq.map((x) => ({ key: String(x), label: fmtSeqLabel(x) }));
  // A link's context or KV precision this page does not offer reads as the
  // default, once the offered ones are known.
  useEffect(() => {
    if (frontSeq.length && !frontSeq.map(String).includes(decCtx)) {
      setDecCtx(frontSeq.map(String).includes("1024") ? "1024" : String(frontSeq[0]));
    }
  }, [frontSeq, decCtx]);
  useEffect(() => {
    if (kvPrecisions.length && !kvPrecisions.some((p) => p.id === kvPrec)) setKvPrec(AS_SHIPPED);
  }, [kvPrecisions, kvPrec]);
  // Each held card is asked on its own, so "loading" is per card: the page
  // waits while any of them is still computing, and names which.
  // A card the reader holds and this render has no slot for yet (the
  // floors are still on their way, so no ask has been made) is computing,
  // not idle: the page said so before it drew several cards and must keep
  // saying it, or the first frame is a blank chart with no word on it.
  const cardStates = gpuSkus.map((sku) => ({
    sku, state: cards[sku]?.state ?? { phase: "queued" } as PerfState,
  }));
  const loadingCards = cardStates.filter((c) => c.state.phase === "loading");
  const queuedCards = cardStates.filter((c) => c.state.phase === "queued");
  const failedCards = cardStates.filter((c) => c.state.phase === "error");
  const frontLoading = loadingCards.length + queuedCards.length > 0;
  // The bar follows the card with the furthest to go — the others finish
  // under it, and a bar per card slid out of step all over the page.
  const frontProgress = loadingCards
    .map((c) => (c.state?.phase === "loading" ? c.state.progress : undefined))
    .filter((p): p is { done: number; total: number } => p != null)
    .sort((a, b) => (a.total - a.done) - (b.total - b.done)).pop();
  const frontJobs = loadingCards
    .map((c) => (c.state?.phase === "loading" ? c.state.jobsDone ?? 0 : 0))
    .reduce((a, b) => a + b, 0) || undefined;
  // Says which card is being computed and which are waiting their turn:
  // naming all three as "computing" would be a page claiming work it has
  // not asked for yet.
  const frontWaitingText = `Computing the decode frontier on ${
    loadingCards.map((c) => c.sku).join(", ") || gpuSkus.join(", ")}…${
    queuedCards.length ? ` ${queuedCards.map((c) => c.sku).join(", ")} after it.` : ""}`;
  const frontWaiting = frontLoading
    ? <span id="g-front-waiting">{frontWaitingText}</span>
    : null;
  // The server's progress counts models; between two of them the compute
  // jobs it finished say the work is moving (a model is dozens of layouts).
  const frontNote = "Every model is priced under every layout; a GPU not yet computed can take hours, and each model is kept once computed — leaving the page stops the computation, and coming back resumes from the models already kept."
    + (frontJobs ? ` ${frontJobs.toLocaleString()} compute jobs finished so far.` : "");
  // The frontier is the long pole, so the one bar tracks it while both run;
  // the model list gets the bar only if the frontier lands first.
  const galleryComputing: { label: string; progress?: { done: number; total: number }; unit?: string; note?: string } | null =
    frontLoading
      ? {
          label: frontWaitingText,
          progress: frontProgress,
          unit: "models",
          note: factsComputing ? `${frontNote} The model list is loading alongside it.` : frontNote,
        }
      : factsComputing
        ? { label: "Loading models", progress: factsProgress, unit: "models" }
        : null;
  const frontFailed = failedCards.length
    ? <span>Could not load the decode frontier on {failedCards.map((c) => c.sku).join(", ")}: {
        failedCards.map((c) => (c.state?.phase === "error" ? c.state.message : "")).join("; ")}
        <button id="g-front-retry" type="button" className="ml-2 px-2 py-0.5 border border-gray-300 rounded text-gray-700 bg-white hover:bg-gray-50" onClick={() => setFrontTry((n) => n + 1)}>Retry</button></span>
    : null;
  // A card whose curves on screen were priced under another view: the
  // chart says so rather than passing them off as this view's.
  const staleCards = floors === null ? [] : loaded
    .filter((c) => c.view.key !== frontierKey(c.sku, floors, draft)).map((c) => c.sku);
  const frontStale = staleCards.length > 0;
  /** `names` said once per card, the card named only when several are
   *  held: with one card on the chart there is nothing to attribute. */
  const byCard = (per: { sku: string; names: string[] }[]): string => per
    .filter((x) => x.names.length)
    .map((x) => (manyCards ? `${x.sku}: ${x.names.join(", ")}` : x.names.join(", ")))
    .join(" · ");
  // Checked models that draw no frontier at this context, per card: every
  // layout refused or failed, or none serves this context there. While a
  // card computes, a model not yet arrived is pending, not missing.
  const frontMissing = loaded.map(({ sku, view }) => {
    const byId = new Map((view.data.models || []).map((m) => [m.model_id, m]));
    const computing = cards[sku]?.state.phase === "loading";
    return {
      sku,
      names: perfModels
        .filter((m) => !computing || byId.has(m.model_id))
        .filter((m) => !noDraft.has(m.model_id))
        .filter((m) => !(byId.get(m.model_id)?.frontier?.[decCtx] || []).length)
        .map((m) => shortName(m.model_id)),
    };
  });
  const frontNoDraft = perfModels.filter((m) => noDraft.has(m.model_id)).map((m) => shortName(m.model_id));
  // Checked models whose speculative step failed under some layout: those
  // layouts' points are missing at this K, and the server says why.
  // An entry carries a failure under the view it failed in: a card drawn
  // under plain decode says nothing about what its speculative views did.
  const frontDraftErrors = curves
    .filter((c) => cards[c.sku]?.view?.draft != null)
    .flatMap((c) => (c.entry?.draft_errors || []).map((e) => `${
      manyCards ? `${shortName(c.modelId)} on ${c.sku}` : shortName(c.modelId)
    } ${e.layout}: ${e.error}`));
  // What the page asked for, not what a card's payload says it asked
  // for: the subtitle describes this view, and a card still showing an
  // older view is called stale rather than allowed to word the sentence.
  const frontDraft = draft;
  const maxGpus = shared.maxGpus;
  const drawnCardNames = (loaded.length ? loaded.map((c) => c.sku) : gpuSkus).join(", ");
  const decodeChart = (
    <FrontierChart
      empty={frontFailed ?? frontWaiting
        ?? (loaded.length && !frontStale
          ? `no model serves this context on ${manyCards ? "these GPUs" : drawnCardNames}` : undefined)}
      stale={frontStale ? <span>Showing {staleCards.join(", ")} — {frontFailed ?? (frontLoading ? frontWaitingText : null)}</span> : undefined}
      title={`Decode Pareto frontier — ${fmtSeqLabel(Number(decCtx))} context · ${drawnCardNames}`}
      subtitle={`Each point is the best layout${maxGpus ? ` of up to ${maxGpus} GPUs` : ""} (TP / EP / DP / CP) at one batch per GPU, named where it changes (hover a curve for every point, click its line to hold it in front); up and to the right is better.${frontDraft
        ? ` Speculative decoding, K = ${frontDraft.k} at acceptance α = ${frontDraft.alpha}: each step counts ${frontDraft.countDraft
          ? "the K draft forwards through the model's MTP draft and the verify"
          : "the target's verify alone"} over K + 1 positions, and keeps 1 + α·K tokens per request.`
        : ""}${manyCards
          ? ` Each card is one line form (${gpuSkus.map((sku) => `${sku} ${cardForm[sku].lineType}`).join(", ")}) and each model one colour, so a model's cards read as one family.`
          : ""} Click a point itself to open it in Inference as a plan: the same card, context, batch and layout, priced the way the line you clicked is priced. Solid is SOL; dashed is measured where Kernel Bench covers the step.${partialOn
          ? " Dotted is partial measured: measured ops at their measured time, the rest at SOL — hover a point for the share of its time that is measured." : ""}`}
      controls={<Tabs options={decodeTabs} value={decCtx} onChange={setDecCtx} idPrefix="g-dec-tab" />}
      series={frontierSeries}
      onPoint={(s, p, track) => openPlan(s.key, p, track)}
      height={500}
      footer={
        <CoverageTable
          rows={curves.map((c) => ({ key: c.series.key, modelId: c.modelId, gpuSku: c.sku,
            label: c.series.label, color: c.series.color, track: c.entry?.measured_track }))}
          ctx={decCtx}
        />
      }
    />
  );
  const status: ReactNode = gpuError
    ? `Failed to load GPUs: ${gpuError}`
    : frontLoading
      ? `Computing ${loadingCards.map((c) => c.sku).join(", ") || "…"}${
          frontProgress ? ` — ${frontProgress.done} / ${frontProgress.total} models` : ""}…${
          queuedCards.length ? ` ${queuedCards.map((c) => c.sku).join(", ")} queued` : ""}`
      : failedCards.length
        ? "Failed — see the chart below"
        : (() => {
            // Per card: how many of its models priced. The set of models is
            // the corpus either way, but a card can fail one the other
            // served, so each card says its own count.
            const per = loaded.map(({ sku, view }) => {
              const models = view.data.models || [];
              const failed = models.filter((m) => m.error).map((m) => shortName(m.model_id));
              return { sku, ok: models.length - failed.length, total: models.length, failed };
            });
            if (!per.length) return `0 models · ${gpuSkus.join(", ")}`;
            let msg = manyCards
              ? `${per.map((x) => `${x.sku} ${x.ok}/${x.total}`).join(" · ")} models`
              : `${per[0].ok}/${per[0].total} models · ${per[0].sku}`;
            const failedNote = byCard(per.map((x) => ({ sku: x.sku, names: x.failed })));
            if (failedNote) msg += ` · failed: ${failedNote}`;
            return msg;
          })();
  const frontMissingText = byCard(frontMissing);
  const frontMissingNote = frontMissingText ? (
    <p id="g-front-missing" className="-mt-3 mb-6 px-1 text-xs text-gray-500">
      No frontier at {fmtSeqLabel(Number(decCtx))}: {frontMissingText}
    </p>
  ) : null;
  const frontNoDraftNote = frontNoDraft.length ? (
    <p id="g-front-no-draft" className="-mt-3 mb-6 px-1 text-xs text-gray-500">
      Not drawn with the draft counted (no MTP draft): {frontNoDraft.join(", ")}
    </p>
  ) : null;
  const frontDraftErrorNote = frontDraftErrors.length ? (
    <p id="g-front-draft-errors" className="-mt-3 mb-6 px-1 text-xs text-amber-800">
      Speculative step failed to price, those layouts not drawn: {frontDraftErrors.join("; ")}
    </p>
  ) : null;
  const cardDisagreement = shared.disagree ? (
    <p id="g-card-disagreement" className="-mt-3 mb-6 px-1 text-xs text-red-700">
      These cards were priced over different contexts or GPU bounds; the
      chart reads {loaded[0]?.sku}'s. Reload the page.
    </p>
  ) : null;
  // Clicking a point opens the Inference page on that deployment — the
  // card the curve was priced on, the context tab, the point's own batch
  // and its layout, under the floors, output length and speculative step
  // this view priced it with. Everything the plan needs is already on the
  // page: the layout's axes come from the model's `layouts` table (the
  // label is one-way), so nothing is re-derived from the picture.
  const planHref = (c: Curve, p: FrontierPt, track: FrontierTrack): string | null => {
    const layout = (c.entry?.layouts || []).find((l) => l.layout === p.layout);
    // No layout, no batch, or a layout with an axis this link cannot
    // state, no link: a plan for a deployment other than the clicked
    // point, under that point's name, is the one wrong answer here. A
    // point with no batch would be priced at the card's KV-bound max
    // rather than at the batch that was drawn.
    if (!layout?.parallel || !p.batch) return null;
    if (!linkableDeployment(layout.parallel as Record<string, unknown>)) return null;
    // Everything comes off the view this curve was read from, never off
    // what the page holds now: a stale curve stays on screen while its
    // card recomputes, it stays clickable, and it was priced under its own
    // floors and its own draft.
    const { floors: at, draft: under, data } = c.view;
    const outTok = data.config?.output_tokens;
    return inferenceHref(c.modelId, {
      gpu: c.sku,
      seq: Number(decCtx),
      batch: p.batch,
      par: parallelOf(layout.parallel),
      cpScheme: (layout.parallel as { cp_scheme?: string }).cp_scheme,
    }, {
      // The line the point was read off decides how the plan prices its
      // kernels: the roofline alone, or measured where the corpus covers
      // the op. Opening a roofline point in the measured mode would show
      // a number the reader never saw.
      selection: track === "sol" ? "theoretical_only" : "envelope",
      overlap: data.config?.overlap_mode || "sbo",
      overlap_features: (data.config?.overlap_features || [
        "tp_allreduce", "cp_ulysses",
      ]).join(","),
      ...(outTok ? { out_tok: String(outTok) } : {}),
      ...(at.comm_latency_us !== undefined
        ? { comm_lat: String(at.comm_latency_us) } : {}),
      ...(at.launch_floor_us !== undefined
        ? { launch_floor: String(at.launch_floor_us) } : {}),
      ...(under ? {
        // `spec_mode` is a switch, not a preset table: the page reads any
        // value but "none" as on and writes "eagle" back, so that is the
        // one word this hash has for it. K and α ride beside it.
        spec_mode: "eagle",
        spec_drafts: String(under.k),
        spec_alpha: String(under.alpha),
        ...(under.countDraft ? { spec_draft: "recursive" } : {}),
      } : {}),
    });
  };
  // The subtitle promises every point opens as a plan. A point whose
  // layout the entry does not describe cannot keep that promise, and the
  // page says which rather than swallowing the click: the one wrong
  // answer here would be opening a plan for some other deployment.
  const unplannable = useMemo(() => {
    const out = new Set<string>();
    for (const c of curves) {
      const rows = new Map((c.entry?.layouts || []).map((l) => [l.layout, l]));
      // All three lines are clickable, so all three are checked.
      for (const p of [...c.series.points, ...(c.series.measured || []),
                       ...(c.series.partial || [])]) {
        if (p.layout == null) continue;  // a band vertex, not a rung
        const par = rows.get(p.layout)?.parallel as Record<string, unknown> | undefined;
        if (!par || !p.batch || !linkableDeployment(par)) out.add(p.layout);
      }
    }
    return [...out];
  }, [curves]);
  const openPlan = (key: string, p: FrontierPt, track: FrontierTrack) => {
    const curve = curves.find((c) => c.series.key === key);
    const href = curve ? planHref(curve, p, track) : null;
    if (href) navigate(href);
  };
  const noPlanNote = unplannable.length ? (
    <p id="g-no-plan" className="-mt-3 mb-6 px-1 text-xs text-amber-800">
      No plan to open on these layouts — this link cannot state them, or
      their points carry no batch: {unplannable.join(", ")}
    </p>
  ) : null;
  const frontFootnote = (
    <p id="g-front-footnote" className="-mt-3 mb-6 px-1 text-xs text-gray-400">
      SOL is a speed-of-light roofline: each kernel at max(compute, memory, comm, launch), with routed expert-parallel all-to-alls overlapped under SBO (single-batch overlap; split and sync overhead unmodelled), and every link hop at the link latency, a hop across nodes also at the card's RDMA hop latency (gpu_specs.csv, after NCCL's own tuning model).
    </p>
  );

  return (
    <main className="w-full page-shell py-4 sm:py-8 flex-1">
      <section className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Model Gallery</h1>
      </section>

      {galleryComputing ? (
        // A corner note, not a banner: the page draws each model as it
        // lands, so what is still computing is a footnote to what is there.
        <div id="g-computing" role="status" title={galleryComputing.note}
          className="fixed bottom-4 right-4 z-40 max-w-xs rounded-md border border-amber-200 bg-white/95 px-3 py-2 text-xs text-gray-600 shadow-sm">
          <ComputeProgress
            compact
            label={galleryComputing.label}
            progress={galleryComputing.progress}
            unit={galleryComputing.unit}
          />
        </div>
      ) : null}

      <ScatterChart
        empty={factsEmpty}
        title="Model scale over time — total size and activated params"
        controls={timeline.placed ? (
          <span id="g-timeline-count" className="text-xs text-gray-500 tabular-nums">{timeline.placed} models</span>
        ) : null}
        subtitle="The whole corpus, not the selection below. Area = activated params. Colour = family."
        series={timeline.series}
        xTitle="Release date"
        yTitle="Total parameters (log)"
        yLog
        xFmt={fmtYearMonth}
        xInterval={0.25}
        yFmt={fmtCompact}
        height={560}
        note={unplacedNotes.length ? (
          <div id="g-unplaced" className="mt-2 text-11 text-gray-500">
            {unplacedNotes.map((u) => (
              <p key={u.missing}>Not placed — {u.missing}: {u.names.join(", ")}.</p>
            ))}
          </div>
        ) : null}
      />

      <section className="card p-4 mb-6">
        <div className="text-xs font-semibold text-gray-700 mb-2">
          Vendors
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <div className={PICK_BOXED}>
            <MultiPick
              id="g-f-vendor"
              label="Vendor"
              options={allVendors}
              picked={heldVendors}
              text={(v) => v}
              onChange={setVendors}
              emptyText="every vendor"
            />
          </div>
          <button id="g-f-reset" type="button" className="text-xs px-3 py-1.5 border border-gray-300 rounded-lg text-gray-600 hover:bg-gray-50"
            onClick={() => setVendors(landingVendors)}>Reset</button>
          <div className="flex-1" />
          <div id="g-f-count" className="text-xs text-gray-500">{factModels ? `${filtered.length} / ${allOk.length} models offered` : "Loading models…"}</div>
        </div>
      </section>

      <section className="card p-4 mb-6">
        <div className="flex flex-wrap items-center gap-2 mb-2 text-xs">
          <span className="font-semibold text-gray-700">Models</span>
          <span className="font-normal text-gray-400">— the KV and decode charts plot the checked ones</span>
          <span id="g-pick-count" className="text-gray-400">{factModels ? `${perfModels.length} / ${filtered.length} in the charts` : "Loading models…"}</span>
          <button id="g-pick-all" type="button" className="px-2 py-0.5 border border-gray-300 rounded text-gray-600 hover:bg-gray-50"
            title={filtered.length > PICK_MAX
              ? `The ${PICK_MAX} most recently released of them — more curves than that the chart cannot tell apart.`
              : "Every model offered."}
            onClick={() => {
              const next: Record<string, boolean> = {};
              newestFirst.slice(0, PICK_MAX).forEach((m) => { next[m.model_id] = true; });
              setPicked(next);
            }}>{filtered.length > PICK_MAX ? `Newest ${PICK_MAX}` : "All"}</button>
          <button id="g-pick-default" type="button"
            title="One checkpoint per architecture out of the filtered models, biggest first: checkpoints that share an architecture at one set of sizes draw the same curve, so the newest of them stands for the group."
            className="px-2 py-0.5 border border-gray-300 rounded text-gray-600 hover:bg-gray-50" onClick={() => setPicked(null)}>Default</button>
        </div>
        <div className="max-h-64 overflow-y-auto divide-y divide-gray-100">
          {byFamily.map(({ fam, models }) => {
            const ids = models.map((m) => m.model_id);
            const on = ids.filter((id) => perfSet.has(id)).length;
            return (
              <div key={fam} className="flex items-start gap-3 py-2">
                <label className="group shrink-0 w-40 inline-flex items-center gap-2 pt-1 text-xs cursor-pointer select-none">
                  <input
                    id={`g-pick-fam-${fam}`}
                    type="checkbox"
                    className="accent-gray-700"
                    checked={on === ids.length && ids.length > 0}
                    ref={(el) => { if (el) el.indeterminate = on > 0 && on < ids.length; }}
                    onChange={() => toggleFamily(ids)}
                  />
                  {/* The family's colour on the timeline above; the chips
                      beside it carry each checked model's line colour. */}
                  <span
                    className="inline-block w-2 h-2 rounded-sm shrink-0"
                    title="Colour on the timeline"
                    style={{ background: famColor[fam] || "#888" }}
                  />
                  <span className="font-semibold text-gray-800 truncate group-hover:text-gray-950">{fam}</span>
                  <span className="ml-auto px-1.5 rounded-full bg-gray-100 text-10 tabular-nums text-gray-500">{on}/{ids.length}</span>
                </label>
                <div className="flex flex-wrap gap-1.5 min-w-0">
                  {models.map((m) => {
                    const checked = perfSet.has(m.model_id);
                    // At least one model stays on — an empty pick is
                    // a dead chart.
                    const locked = checked && perfModels.length <= 1;
                    return (
                      <label
                        key={m.model_id}
                        className={`g-pick-chip inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs transition-colors select-none has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-gray-400 ${
                          checked
                            ? "bg-white border-gray-300 text-gray-800 shadow-sm"
                            : "bg-gray-50 border-transparent text-gray-400 hover:text-gray-600 hover:bg-gray-100"
                        } ${locked ? "cursor-not-allowed" : "cursor-pointer"}`}
                      >
                        <input
                          type="checkbox"
                          className="sr-only"
                          value={m.model_id}
                          checked={checked}
                          disabled={locked}
                          onChange={() => toggleModel(m.model_id)}
                        />
                        <span
                          className={`inline-block w-2 h-2 rounded-full ${checked ? "" : "opacity-30"}`}
                          style={{ background: modelColor[m.model_id] || "#9ca3af" }}
                        />
                        {shortName(m.model_id)}
                      </label>
                    );
                  })}
                </div>
              </div>
            );
          })}
          {!sortedFiltered.length && (
            <span className="text-xs text-gray-400">{factModels ? "no models pass the filter" : factsEmpty}</span>
          )}
        </div>
      </section>

      <KvBarChart
        title={facts?.kv_title ?? ""}
        controls={kvPrecisions.length > 1
          ? <Tabs options={kvPrecisions.map((p) => ({ key: p.id, label: p.label }))} value={kvPrec} onChange={setKvPrec} idPrefix="g-kv-prec" />
          : null}
        empty={factsEmpty}
        subtitle="256K / 1M context."
        rows={kvRows}
      />

      <section className="card p-4 mb-6">
        <div className="text-xs font-semibold text-gray-700 mb-2">
          Performance
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <div className="block text-xs max-w-full">
            {gpus.length ? (
              // Several cards on one set of axes: the same control the
              // Scaling panel holds its cards with (`MultiPick`). One card
              // has to stay held — a frontier is priced on a card, so
              // there is no "any" to fall back to.
              <div className={PICK_BOXED}>
                <MultiPick
                  id="g-gpu"
                  label="GPU"
                  atLeastOne
                  options={cardOptions}
                  picked={gpuSkus}
                  text={(sku) => sku}
                  onChange={(next) => setGpuSkus(heldCards(next, cardOptions))}
                />
              </div>
            ) : (
              <select id="g-gpu" className="mt-1 block max-w-full text-sm border border-gray-300 rounded-lg px-3 py-1.5 bg-white min-w-[10rem]" value="" disabled>
                <option value="">{gpusLoading ? "Loading GPUs…" : "No GPUs loaded"}</option>
              </select>
)}
          </div>
          <label className="block text-xs" title="One link traversal's latency inside a node; a hop across nodes waits this plus the card's RDMA hop latency. A collective pays it once per hop its schedule waits on: an all-reduce of N ranks 2·log2 N, a reduce-scatter / all-gather / all-to-all log2 N. Applies on Enter or leaving the box.">
            <span className="font-medium text-gray-600">Link latency (µs)</span>
            <input id="g-comm-latency" type="number" min={0} step={0.5}
              className="mt-1 block w-28 text-sm border border-gray-300 rounded-lg px-3 py-1.5"
              value={floorDraft.comm}
              onChange={(e) => setFloorDraft((d) => ({ ...d, comm: e.target.value }))}
              onBlur={applyFloors}
              onKeyDown={(e) => { if (e.key === "Enter") applyFloors(); }} />
          </label>
          <label className="block text-xs" title="The shortest one kernel launch takes, however little it does. Applies on Enter or leaving the box.">
            <span className="font-medium text-gray-600">Kernel launch floor (µs)</span>
            <input id="g-launch-floor" type="number" min={0} step={0.5}
              className="mt-1 block w-28 text-sm border border-gray-300 rounded-lg px-3 py-1.5"
              value={floorDraft.launch}
              onChange={(e) => setFloorDraft((d) => ({ ...d, launch: e.target.value }))}
              onBlur={applyFloors}
              onKeyDown={(e) => { if (e.key === "Enter") applyFloors(); }} />
          </label>
          <label className="flex items-center gap-1.5 text-xs pb-2" title="Partial measured: each op Kernel Bench has measured at its measured time, every other op at its SOL time. Drawn dotted; each point says how much of its time is real measurement.">
            <input id="g-partial-on" type="checkbox" checked={partialOn} onChange={(e) => setPartialOn(e.target.checked)} />
            <span className="font-medium text-gray-600">Partial measured</span>
          </label>
          <label className="flex items-center gap-1.5 text-xs pb-2" title="EAGLE-style speculative decoding: each step verifies K draft tokens in one forward over K + 1 positions and keeps 1 + α·K tokens per request. Target only counts that verify alone, for every model; Draft + target adds the K one-token draft forwards through the model's own MTP draft, so only models with one are drawn. Kernel Bench covers this speculative step where every key is measured.">
            <input id="g-spec-on" type="checkbox" checked={specOn} onChange={(e) => setSpecOn(e.target.checked)} />
            <span className="font-medium text-gray-600">Speculative decoding (EAGLE)</span>
          </label>
          {specOn && (
            <>
              <label className="block text-xs" title="Draft tokens per step (K): the draft's forwards, and the verify's width K + 1.">
                <span className="font-medium text-gray-600">Draft tokens K</span>
                <select id="g-spec-k" className="mt-1 block text-sm border border-gray-300 rounded-lg px-3 py-1.5 bg-white"
                  value={specK} onChange={(e) => setSpecK(Number(e.target.value))}>
                  {axes.draft_tokens.map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
              <label className="block text-xs" title="Acceptance rate α: the mean fraction of the K drafts the verify keeps. It moves only the tokens a step keeps (1 + α·K), not the step's time.">
                <span className="font-medium text-gray-600">Acceptance α</span>
                <select id="g-spec-alpha" className="mt-1 block text-sm border border-gray-300 rounded-lg px-3 py-1.5 bg-white"
                  value={specAlpha} onChange={(e) => setSpecAlpha(Number(e.target.value))}>
                  {axes.acceptance_rates.map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
              </label>
              <label className="block text-xs" title="Target only: the verify forward alone, every model. Draft + target: also the K draft forwards through the model's MTP draft; a model with none is listed under the chart.">
                <span className="font-medium text-gray-600">Counts</span>
                <select id="g-spec-count" className="mt-1 block text-sm border border-gray-300 rounded-lg px-3 py-1.5 bg-white"
                  value={specCountDraft ? "draft" : "target"} onChange={(e) => setSpecCountDraft(e.target.value === "draft")}>
                  <option value="target">{SPEC_COUNT_LABELS.target}</option>
                  <option value="draft">{SPEC_COUNT_LABELS.draft}</option>
                </select>
              </label>
            </>
          )}
          <div className="flex-1" />
          <div id="g-status" className="text-xs text-gray-500">{status}</div>
        </div>
      </section>

      {decodeChart}
      {frontFootnote}
      {frontMissingNote}
      {frontNoDraftNote}
      {frontDraftErrorNote}
      {noPlanNote}
      {cardDisagreement}
    </main>
  );
}
