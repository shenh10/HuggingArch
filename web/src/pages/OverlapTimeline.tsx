import { fmtTime } from "../format";
import type { PhaseMetrics } from "./ResultSummary";

type Bar = {
  label: string;
  start: number;
  duration: number;
  lane: 0 | 1;
  kind: "pre" | "compute" | "comm";
};

const BAR_COLORS = {
  pre: "bg-gray-300",
  compute: "bg-amber-400",
  comm: "bg-sky-500",
} as const;

function sboBars(stages: Record<string, number>): { bars: Bar[]; total: number } {
  const pre = (stages.attention || 0) + (stages.dense_ffn || 0)
    + (stages.other || 0);
  const dispatch = stages.routed_dispatch || 0;
  const shared = stages.shared_expert || 0;
  const routed = stages.routed_expert || 0;
  const down = stages.routed_expert_down_gemm || 0;
  const combine = stages.routed_combine || 0;

  const dispatchEnd = pre + Math.max(dispatch, shared);
  const combineStart = dispatchEnd + routed;
  const total = combineStart + Math.max(combine, down);

  const bars: Bar[] = ([
    { label: "pre-dispatch", start: 0, duration: pre, lane: 0, kind: "pre" },
    { label: "dispatch", start: pre, duration: dispatch, lane: 0, kind: "comm" },
    { label: "routed expert", start: dispatchEnd, duration: routed, lane: 0, kind: "compute" },
    { label: "combine", start: combineStart, duration: combine, lane: 0, kind: "comm" },
    { label: "shared expert", start: pre, duration: shared, lane: 1, kind: "compute" },
    { label: "down GEMM", start: combineStart, duration: down, lane: 1, kind: "compute" },
  ] satisfies Bar[]).filter((bar) => bar.duration > 0);

  return { bars, total };
}

function tboBars(stages: Record<string, number>): { bars: Bar[]; total: number } {
  const pre = ((stages.attention || 0) + (stages.dense_ffn || 0)
    + (stages.other || 0)) / 2;
  const moe = ((stages.shared_expert || 0) + (stages.routed_expert || 0)
    + (stages.routed_expert_down_gemm || 0)) / 2;
  const dispatch = (stages.routed_dispatch || 0) / 2;
  const combine = (stages.routed_combine || 0) / 2;

  const dispatch0End = pre + dispatch;
  const moe0End = dispatch0End + moe;
  const combine0End = moe0End + combine;
  const pre1Start = pre;
  const dispatch1Start = Math.max(dispatch0End, pre1Start + pre);
  const dispatch1End = dispatch1Start + dispatch;
  const moe1Start = Math.max(moe0End, dispatch1End);
  const moe1End = moe1Start + moe;
  const combine1Start = Math.max(combine0End, moe1End);
  const total = combine1Start + combine;

  const bars: Bar[] = ([
    { label: "pre⁰", start: 0, duration: pre, lane: 0, kind: "pre" },
    { label: "dispatch⁰", start: pre, duration: dispatch, lane: 0, kind: "comm" },
    { label: "MoE⁰", start: dispatch0End, duration: moe, lane: 0, kind: "compute" },
    { label: "combine⁰", start: moe0End, duration: combine, lane: 0, kind: "comm" },
    { label: "pre¹", start: pre1Start, duration: pre, lane: 1, kind: "pre" },
    { label: "dispatch¹", start: dispatch1Start, duration: dispatch, lane: 1, kind: "comm" },
    { label: "MoE¹", start: moe1Start, duration: moe, lane: 1, kind: "compute" },
    { label: "combine¹", start: combine1Start, duration: combine, lane: 1, kind: "comm" },
  ] satisfies Bar[]).filter((bar) => bar.duration > 0);

  return { bars, total };
}

function PlanTimeline({
  title, bars, total, current, hidden,
}: {
  title: string;
  bars: Bar[];
  total: number;
  current: boolean;
  hidden?: number;
}) {
  if (!Number.isFinite(total) || total <= 0) return null;
  const pct = (value: number) => (total > 0 ? (value / total) * 100 : 0);

  return (
    <div className="rounded-xl border border-gray-200 p-4">
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="flex items-center gap-2">
          <h4 className="text-sm font-semibold text-gray-800">{title}</h4>
          {current && (
            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-medium text-amber-800">
              planner
            </span>
          )}
        </div>
        <div className="text-xs text-gray-500">
          {fmtTime(total)}
          {hidden != null && hidden > 0 ? ` · hides ${fmtTime(hidden)}` : null}
        </div>
      </div>
      <div className="relative h-[68px] rounded-lg bg-gray-50 overflow-hidden">
        <div className="absolute inset-x-0 top-[30px] h-px bg-gray-200" />
        {bars.map((bar) => (
          <div
            key={`${bar.lane}-${bar.label}`}
            className={`absolute h-[28px] rounded-md ${BAR_COLORS[bar.kind]} overflow-hidden`}
            style={{
              left: `${pct(bar.start)}%`,
              width: `${Math.max(0.5, pct(bar.duration))}%`,
              top: `${bar.lane === 0 ? 1 : 39}px`,
            }}
            title={`${bar.label}: ${fmtTime(bar.duration)}`}
          >
            <div className="h-full w-full flex items-center justify-between px-1.5 text-[10px] font-medium text-gray-800">
              <span className="truncate">{bar.label}</span>
              <span className="shrink-0 opacity-80">{fmtTime(bar.duration)}</span>
            </div>
          </div>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-gray-500">
        {bars.map((bar) => (
          <span key={`legend-${bar.lane}-${bar.label}`}>
            {bar.label} {fmtTime(bar.duration)}
          </span>
        ))}
      </div>
    </div>
  );
}

export function OverlapTimeline({ phase }: { phase?: PhaseMetrics }) {
  const overlap = phase?.overlap;
  const stages = overlap?.stage_t_sol_s;
  const plans = overlap?.plans;
  if (!overlap || !stages || !Object.values(stages).some((v) => (v || 0) > 0)) {
    return null;
  }

  const sbo = sboBars(stages);
  const tbo = tboBars(stages);
  const current = (overlap.mode || "").toLowerCase();

  return (
    <section id="infer-overlap-timeline" className="card p-5">
      <div className="flex items-baseline justify-between gap-3 mb-1">
        <h3 className="text-sm font-semibold text-gray-900">Overlap schedule</h3>
        <div className="text-xs text-gray-500">
          serial {fmtTime(overlap.serial_t_sol_s ?? 0)}
        </div>
      </div>
      <p className="text-xs text-gray-500 mb-4">
        The planner compares SBO and TBO for this deployment; bars mark each
        stage&apos;s modelled time. These are mode-only critical paths;
        non-routed feature overlap is priced separately.
      </p>
      <div className="grid gap-4 md:grid-cols-2">
        <PlanTimeline
          title="SBO"
          bars={sbo.bars}
          total={plans?.sbo?.t_sol_s ?? sbo.total}
          hidden={plans?.sbo?.hidden_comm_s}
          current={current === "sbo"}
        />
        <PlanTimeline
          title="TBO"
          bars={tbo.bars}
          total={plans?.tbo?.t_sol_s ?? tbo.total}
          hidden={plans?.tbo?.hidden_comm_s}
          current={current === "tbo"}
        />
      </div>
    </section>
  );
}
