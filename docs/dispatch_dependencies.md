# A walk states what its dispatch depended on

**Status: design R3.** R1 was reviewed (design review, not signed: card
completeness, the recorder's owner, batch=1); R2 folded those in and staged
the work; R3 states the recorded fact as one general structure — a walk is
a law and its *domain* — of which stage 1a's dims questions, 1b's pinned
counts and stage 2's card answers are all instances. Stages 1a, 1b and 2
are implemented on `feat/spec-decode-one-declaration` in this form; 3 is
not.

## The structure: a walk is a law and its domain

The **environment** of a walk is everything its result may depend on that
it did not fix, in one closed vocabulary of variables:

* **point** variables — the workload's counts (`Workload.symbols`: `B`,
  `s_input`, `s_output`, `s_prefix`, `s_verify`, `rho`);
* **card** variables (stage 2) — the facts a card answers a dispatch or a
  precision choice with (`card_dispatch_facts` and the peak families:
  `cc`, `device`, `peak[f]`).

A **dependency** (`arch/eval/domain.Dependency`) is one decision the walk
took off that environment: a predicate over its variables — a SymPy
boolean, kept as the text the walk wrote — and the truth the walk took.
Only predicates that read an environment variable are recorded; a decision
over the model's own constants is the program's, not the environment's.

A walk's **domain** (`WalkDomain`) is the conjunction of its dependencies,
each as taken: `D = ∧ (p if taken else ¬p)`. The walk is right exactly at
the environments `D` admits; one rule answers every reuse question —
`D(card, point)`. A decision the walk *could not* take (a dispatch
condition over an extent it left a law) is taken as false and recorded like
any other, so the domain leaves out where it holds.

Every special case the code grew is an instance:

| today | as a domain |
|---|---|
| a walk at verify width 1 (`walked_as_number`) | `D ⊇ (s_verify = 1)` |
| 1a: a fusion `dims` condition over a symbol | `(Eq(s_verify,1), false)`; sglang `hc_combine_norm`: `(Eq(B,1) ∧ Eq(s_verify,1), false)` |
| 1b: a walk with the batch pinned at 1 | `D ⊇ (B = 1)` |
| stage 2: Kimi-K3's `fused_kda_decode` bound on H100 | `(cc ≥ 9.0, true)` on a width-1 walk (its width is the number there); on the speculating walk, one decision `(Eq(s_verify,1) ∧ cc ≥ 9.0, false)` |
| stage 2: sglang's MXFP4 launch on H100 | `(cc < 10.0, true)` |
| stage 2: an FP8 leaf's peak column | `(peak[fp8], true)` |

## How a card is projected

A card `c` fixes the card variables. Substituting them into a walk's domain
leaves its **residual** domain `D_c` over the point alone:

1. **Structure.** Where `D_c` admits the point, the walk's rows and law are
   `c`'s: reuse it. Where `D_c` is false everywhere (`c` answers some card
   dependency otherwise — an FP8 checkpoint's `peak[fp8]` on A100), `c`
   needs a walk of its own. Where it admits some points only (all but batch 1), the
   rest are walked with the refusing dependency's assignment pinned.
2. **Price.** As today: the card's peaks, bandwidths, fabric and HBM are
   substituted into the law's card symbols (`cardBinding`); they never enter
   the domain.

A producer walks a model on its first card, computes `D_c` for every other
card, and walks only what no kept walk's domain covers — so a BF16 Llama
(no card dependency) walks once for every card; Kimi-K3's speculating walk
on H100 serves every card, RTX-4090's plain decode included (its one
decision `(Eq(s_verify,1) ∧ cc ≥ 9.0, false)` is false there whatever the
width: 4090 dispatches no `fused_kda_decode`), and only the cards with
`cc ≥ 9.0` need the width-1 walk beside it; an FP8 checkpoint walks
separately where `peak[fp8]` is false.

**Granularity: one decision, one dependency.** Everything a decision reads
of the environment — the card keys a match asks and the `dims` it cannot
decide — is one predicate, the decision's own conjunction. Split by kind
(`(cc ≥ 9.0, true)` beside `(Eq(s_verify,1), false)`) the domain would be
coarser: RTX-4090 would answer the first otherwise and walk again for the
same rows. So the stage-2 card answerer returns what it was asked and
answered; `admits_match` writes the one dependency; nothing else writes a
domain.

Stage 2 adds `WalkDomain.restrict(card_env) -> WalkDomain` (the residual
`D_c`: a dependency the card decides as taken drops, one it decides
otherwise makes the domain empty, the rest stay), and a closed vocabulary
of card variables with legal symbol names (`device_cuda`, `peak_fp8`, `cc`)
declared once, as `Workload.symbols` declares the point's.

When several kept walks admit a point (plain decode at width 1 is admitted
by a width-1 walk and by a speculating walk whose domain leaves it in),
the reader picks deterministically — the walk with the most counts pinned —
so every process reads the same record and measure name. A reader finds, among a model's kept
walks, the one whose domain admits its (card, point) — the stage-3 typed
entry `admit(card, point)`, the only road to readable rows or law.

## Stages

| stage | what | status |
|---|---|---|
| 1a | `dims` three-valued; a match's undecided conjunction recorded on its `Rewrite` as a dependency taken false (`Rewrite.domain`); the serving law states each phase's domain (`domain`, `draftDomain`); every reader of a walk at a point passes one gate, `WalkDomain.admit` (`ServingLayers.at`, `batch_sweep.rows_at`, `sol_law._checkPoint`), a refused point absent from its grid; the Gallery walks a layout once at a speculative width and walks plain decode at width 1 when a left-out plain point's dependencies read the width alone, or when the speculating walk is refused (plain decode never rests on the draft) | done |
| 1b | the counts a walk pins as numbers become the walk's input (today only `s_verify == 1`): `Workload.walked_as_number`, the cell key (`StepCells`), `rows_at`'s gate and `stated_point` read it; a reader the gate refuses is routed to a walk with the refusing dependency's assignment pinned (sglang `hc_combine_norm`: `B = 1 ∧ s_verify = 1`): `Workload.pinned` names the counts a walk takes as numbers, `pinned_domain` states them, `Workload.counts_read` turns a refusal into the pins; the estimate (`pipeline.analyze`), the direct sweep cell and the parallel sweep's points and ladder rungs (`ContextAnchor.read`) route by `AnotherWalk`. The Gallery's stored grids still leave such a point out (`outside`); a reader projecting one walks it directly | done |
| 2 | card correctness: every card read goes through one recording answerer (`domain.Answers` over `CardEnvironment`) — fusion card keys asked per match with the extents the walk left undecided (one decision, one dependency), precision launch candidates' card keys and MMA families (`ResolvedPrecision._launch_for`), required edge dtypes (`edge_dtypes_for`), the weight-only / ladder choice (moved from `phases.compute_per_op_timing` into `ResolvedPrecision.runs_at`); `ServingDeployment` carries the card only as the environment its answerer asks; `Cell.serving` reuses a build on any card its domain does not contradict (in-process card reuse); readers restrict a domain by the card they read on; oracle `test_card_domain` (fresh build per sheet card class against the reuse rule) green. Serving-law records publish the domain at their walk card (stage 3 publishes it whole) | done |
| 3 | card reuse: a reader keys by card class as today; the producer writes an alias record "class X → bundle of answer set D", D canonical so duplicate writes are idempotent; warm walks a model's first card and only admits and aliases the others; reads take `admit(card, point) -> Admitted` values only; the producer also walks, with the counts pinned, the points a kept walk left `outside` (until then they count as missing in the Gallery coverage, never off its total); `_CapacityPreparation.walks_alike` retires into domain admission, and the class overlay cache picks among admitting walks by the number of counts pinned, with a deterministic tie-break | 3a (estimate roads: one admission gate, restamp moves the framework, anchors and the class overlay pick by domain) done; 3b (records) designed — see "Stage 3 in code (R5)" |


## The one sentence

A walk records every dispatch decision whose answer depended on something
the walk did not fix — a workload count it left symbolic, or a fact of the
card — together with the answer it took; a reader reuses the walk wherever
those recorded questions answer the same way, and walks again only where one
does not. This is the build-systems notion of a *verifying trace* (Mokhov,
Mitchell & Peyton Jones, "Build systems à la carte", 2018): a result is
reusable when every dependency it actually read still has the value it read,
not when some coarser key happens to match.

## Why

Two consumers today key walks more coarsely than the dispatch needs, in
opposite directions.

1. **Workload counts left symbolic.** A walk at a speculative verify width
   leaves `n_verify` a symbol; the batch `B` is a symbol in every walk. A
   fusion whose `when: dims:` lists values of such a dim
   (`GraphCondition.dims`, `arch/eval/fusion.py:1593`) never binds under the
   symbol — "a width the walk left symbolic is in no list". The walk then
   prices every point as if the condition failed, silently:
   * `n_verify: [1]` — vLLM and sglang's Kimi-K3 `fused_kda_decode`
     (`vllm.yaml:466`, `sglang.yaml:391`), sglang's per-channel KDA decode
     (`sglang.yaml:403`). Plain decode read off a speculating walk loses
     them (the R1 review blocker of `5294b370e`).
   * `B: [1], n_verify: [1]` — sglang's `hc_combine_norm` (`sglang.yaml:530`).
     Batch is symbolic in every walk, so the batch-1 point of every sweep
     prices it unfused today. Same class, not yet seen.
   The interim fix on this branch (`a11c1bca4`) walks plain decode at width 1
   for every model — correct, but it doubles every Gallery walk to serve the
   few models a width-1 kernel applies to, and it does not reach the batch
   case.
2. **Card facts.** A walk is keyed by `CardClass` (`framework_bindings/
   __init__.py:876`): every card fact any binding *could* read (device,
   compute capability) plus the dtype peak columns. A BF16 Llama with no
   capability-gated fusion walks the same rows on H100 and B200 but is walked
   once per class, because the class is decided before the walk, over all
   bindings, not over the questions this model's walk asks.

Both are one defect: **which facts a walk's rows depend on is not recorded,
so every reader guesses a key** — too fine for cards (extra walks), too
coarse for symbolic counts (wrong rows).

## The fact and its owner

**Fact:** a walk's domain (`WalkDomain`, above). Its dependencies come from
these askers, each recording through the walk's serving build:

| kind | predicate | asked where | stage |
|---|---|---|---|
| point | the extents a dispatch condition reads lie in its values (`GraphCondition.dims`), when the walk left them laws: taken false | fusion match | 1a (done) |
| point | a count the walk pins as a number equals that number | the walk's input (`Workload`) | 1b |
| card | the card satisfies an entry's `device` / `min_compute_capability` / `below_compute_capability` / `requires_peaks` (`DispatchCondition.card_predicate`), for an entry whose graph matched, a launch candidate, a required edge dtype | fusion match, launch filtering, edge dtypes | 2 |
| card | the card lists a peak column for a family (`peak[f]`), for every family the resolver asks up to and including the one it picks | precision resolution (the weight-only / ladder choice moved there from `phases.compute_per_op_timing`) | 2 |

**Owner:** the serving build of a walk (`build_serving_layers`), not the
eval walk: the eval walk is card-free and shared by every card, and fusion,
launch choice and edge widths are built per binding on top of it. For
stage 1 the owner is the fusion rewrite's record, `Rewrite.domain` (one
`Rewrite` per serving build; `then` meets the domains), published by the
serving law per phase (`domain`, and `draftDomain` for the draft's walk).
Stage 2 adds the card answers to the same build's record. Nothing
downstream re-derives it.

A `dims` dependency is the *conjunction* a match left undecided — every
member extent the walk left a law in the workload's counts, each in its
admitted values (`Dependency.within`; an extent over anything but the
workload's counts is refused) — taken false, and recorded only when every
decided part of the match holds (pattern, roles, other dims,
`world_local`, …), so no dependency is spurious. An environment takes it
otherwise where every extent's law, read there, lies in its values: the
same test a numeric walk makes.

Out of scope by construction: `calibration_overlay.dispatch_for` (a row's
provider, e.g. FA3 at cc [9.0, 10.0)) is asked again on the reader's card at
read time (`_deployment_key` carries the card), a measurement fact, not a
structural dependency.

**Two kinds of refusal, one gate each.** `dim.Assumption` (`Analysis.
admit`) states where a walk's *formulas* hold: a point outside is refused,
no walk answers it. `WalkDomain` states where a walk's *dispatch* is right:
a point outside is `AnotherWalk`, answered by a walk there. Every reader of
a walk at a point passes both: the serving layers at a point
(`ServingLayers.at`), rows moved to a point (`batch_sweep.rows_at`), a law
read at a point (`sol_law._checkPoint`) — one `WalkDomain.admit`. A point
refused there is absent from a grid (`servingLawPoints` → None), never a
failed layout; a pool projection with an absent point does not answer its
cell, which walks itself. The direct roads (`_sweep_cell`'s point loop,
`parallel_sweep`'s points and ladder, both through `ContextAnchor.read`;
the estimate through `pipeline.analyze`) route a point by the
`AnotherWalk` type — never by `ValueError`, which an `Assumption` refusal
also is — to a walk with the refusing dependency's counts pinned. A
sweep's context anchor is walked at batch 1 without asking its domain
(`anchor=True`): it is the walk points are read off, not a point.
Stage 1a is not pushed to origin on its own: with 1b, or after asking.

### Changes inside eval

1. **`dims` becomes three-valued** (stage 1a, done).
   `GraphCondition.admits_match` returns a `MatchAnswer`: holds / fails /
   fails with the conjunction it could not decide, as a `Dependency` taken
   false. The rewrite treats it as failing (today's behaviour, so no row
   changes) and records it in its `Rewrite.domain`.
2. **Pinned counts are the walk's input** (stage 1b). `Workload` states the
   counts it walks as numbers (today only `s_verify == 1`); its domain
   states them; `walked_as_number`, the cell key (`StepCells`), `rows_at`
   and `stated_point` read that. A reader whose point the domain refuses is
   routed to a walk with the refusing dependency's assignment pinned.
3. **Card keys are asked at match time, not at settle time** (stage 2).
   Today `holds_for` settles every entry's card keys when the deployment is
   bound, before any graph is matched, so every capability-gated entry of a
   binding would count as "asked". The settle step keeps every deployment
   key except the card keys; the matcher asks `card_predicate` (through the answerer) only for an
   entry whose graph pattern and graph conditions matched, through the
   recording answerer (an opaque predicate the inference layer injects, as
   it injects `schemes`); launch candidates and edge dtypes likewise.
   `ServingDeployment` keeps the card as one environment field that only
   the answerers are built over (`card_environment`); every card read,
   the provider's (`dispatch_for(answers=)`) included, goes through one.
4. **Peak families are asked through the answerer** (stage 2): every family
   the resolver asks up to and including the one it picks.

`CardClass` stays the identity of records and caches through stage 2 (a
card's environment is a function of its class, `test_gpu_specs`); it
admits no read once stage 3 lands: `card_dispatch_facts` and the
classification check stay as the vocabulary of what a card *can* answer,
and which cards share a walk is the domain's to say.

## Card completeness (stage 2), from the R1 review

Card facts change a walk's rows through more than fusion card keys:
(a) fusion card keys; (b) precision launch candidates filtered by card keys
before the resolver asks any peak — Kimi-K3 on sglang, H100 keeps only the
weight-only MXFP4 launch, B200 the MXFP8 one; (c) required edge dtypes'
card keys (today every card is `cuda`: safe by construction); (d) the
weight-only / ladder choice by peak column in `phases.compute_per_op_timing`
(an FP8 checkpoint's H100 rows read on A100 would keep `act_dtype=F8` with
no peak); (e) whether launches are resolved at all (`serving.py:359`).
Stage 2 routes every one of them through the recording answerer; (d) moves
into precision resolution.

## Stage 2 in code (R4)

**The card environment.** A card is an environment over a closed
vocabulary (`card.CardEnvironment`, built off the sheet row): `cc` (the
compute capability as `10·major + minor`, 0 where the card states none),
`device_<d>` (1 for the card's device, 0 for every other), `peak_<f>` (1
where the sheet lists a peak column for family `f`). The vocabulary is the
one `CardClass` already spans — two cards of one class answer every card
variable alike — so `CardClass` stays the identity of records and caches
until stage 3, now as a consequence rather than a rule.

**The recording answerer** (`domain.Answers`, eval): built over one
environment for one serving build; `decide(predicate)` substitutes it,
takes a predicate still reading workload counts the walk left laws as not
holding, and records `(predicate, truth)` when the predicate read anything.
It is closed when the build finishes; a decision asked after that is an
error, not a late dependency. The build's domain is the rewrite's ∧ the
answerer's ∧ the pinned counts'.

**Where the card is asked** (each through the answerer, nothing else reads
a card while building):

* a fusion entry's card keys — `DispatchCondition.card_predicate()`
  (`device` → `Eq(device_d, 1)`, `min_compute_capability` → `cc ≥ m`,
  `below_compute_capability` → `0 < cc < b`,
  `requires_peaks` → `Eq(peak_f, 1)`) — asked by the matcher only
  for a match whose graph part held, as one predicate with the extents it
  could not decide (`card ∧ dims`): one decision, one dependency;
  `FrameworkBinding.dispatched()` settles deployment keys only;
* a precision launch's card keys and its MMA families' `peak_<f>`, asked
  by the resolver (`ResolvedPrecision._launch_for`) in candidate order, up
  to and including the launch it takes;
* a required edge dtype's card keys, for an entry whose deployment and
  graph parts hold (`edge_dtypes_for`);
* the weight-only / promotion-ladder choice (`peak_<f>` of the launch's
  families, then the edge's), moved from `phases.compute_per_op_timing`
  into the access layer (`LeafAccess.act_dtype`, `converts`), so the rows
  only read it.

`ServingDeployment` loses `device`, `compute_capability`, `peak_families`
for one `card` (its `CardEnvironment`), which nothing in a build reads but
the answerer (`FrameworkBinding.card_environment`); `DispatchCondition.
holds_for` answers deployment keys only. A primitive's provider
(`dispatch_for`) asks the same card predicate through an answerer the
caller builds over the card the rows are keyed on, and records it (the
table's `dispatchDomain`, R6). A
build on no card asks none and takes no card-gated launch.

**Reuse at the cell.** `Cell.serving` keeps the builds of one binding,
stage and timing scope with their domains, and reuses one whose domain the
asking card's environment does not contradict (`WalkDomain.restrict`):
another card that answers every recorded card decision alike reads the
same serving layers — the first card reuse, inside a process.

**Readers.** A reader asks a domain at its point *and* the walk's card:
the serving layers carry their card environment; `rows_at` reads it off the
walk; a serving-law record restricts by its walk card. The residual of a
combined decision over the card is a count predicate, so the router pins
counts exactly as in 1b.

**Oracle 4 (non-interference).** For a kept build, rebuild its serving
layers under every sheet card whose environment its domain admits: rows
(op, order, `act_dtype`, `converts`, fused members) are equal. A card it
does not admit differs in at least one recorded decision.

## Stage 3 in code (R5)

Stage 3 replaces the card class as the rule for "may this walk be read on
that card" with the walk's own record: a card reads a walk exactly where it
answers every card decision the walk recorded alike
(`WalkDomain.contradicts`). It lands in two steps.

**3a — the estimate roads (in process).**

* One gate, `capacity.walks_on(walks, card)`, which *mints* the walks
  read on the card (`OverlayWalk.on_card`: domain asked there, kernels
  dispatched there) or raises `OtherCard`: a road holds walks priced on a
  card only by passing it, so asking the gate and reading as that card's
  cannot come apart. `PendingEstimate.on(card)` is the estimate read on a
  card through it (the rows road `_point_rows`, `keyed_at`,
  `ContextAnchors`); `_stamp_gpu_on_result` and `_class_overlay` call it
  directly; `admits` is "`on` does not raise".
  `Card.refuse_unless_one_class` guards none of them.
* `_restamp_gpu` moves a preparation's price *and* its framework
  deployment (`FrameworkBinding.on_card`): a kernel's provider on the new
  card is asked of that card (`dispatch_for`), and keyed rows carry it
  (`PendingEstimate.keyed_at` → `DeploymentContext.on_card`). It refuses
  nothing; whether a walk reads there is asked where its rows are read.
* A walk read on another card is read *as on that card*
  (`AnalysisResult.on_card`): its readers restrict its domain by the
  reader's environment, so a residual one card leaves (sglang's
  `hc_combine_norm` at `B = 1` on SM100) refuses there and not on Hopper.
* `ContextAnchors` picks, per stage, a walk taken alike that the card
  admits, and walks otherwise; `parallel_sweep._estimate_layout` prepares
  once for its series and hands every card to one set of anchors — a BF16
  Llama walks once for the whole default series, Kimi-K3 on vLLM three
  times. `_class_overlay` is keyed with no card and reads the first kept
  walk (most counts pinned, then canonical domain text) the card admits
  and whose residual there admits the point.
* `_preparation_fields` states `refusal_reason` with the card's price, so
  a restamped preparation refuses a card its weights do not fit as a
  preparation built there would.

**3b, built first — the warm walks a model's classes together.** What a
warm pays per class is the serving build and the rows on top of the eval
walk; a worker job drops its caches when it ends, so classes walked in
separate jobs rebuilt everything. `gallery_frontier.keepSharedWalks(model,
cards)` walks each missing layout once for every class that needs it, in
one job (`_layoutLawsOnCards`): the classes whose card decisions agree
read one serving build (`step_eval.Cell.serving`), and each class's bundle
is kept where and as it was — no record format change. A Gallery view
reads its own layouts from the plan's owner (`_walk_plan`), not from the
manifest a producer wrote (a bundle kept with the Scaling ladder holds
more). `warm.warm_walks_first` runs these first, models in parallel (every
Gallery model on the Gallery's classes, the featured cohort on the Scaling
series' too, `ensureCardWalks` / `ensureSharedWalks`), then the views,
which read the kept bundles. Measured (the Gallery's six cards as it then was, three classes,
every layout including Scaling's ladder): Qwen3-30B-A3B 120.8 s → 77.3 s,
MiniMax-M2.7 143.2 s → 81.5 s; the bundles kept together equal, record for
record, the ones kept class by class (`test_shared_sol_walks`). Over the
corpus's (model, framework) pairs, the sheet's 5 classes need 1.6 decode
builds on average (73 pairs one, 31 two, 22 three).

**3b, the rest — content-addressed records (designed, not built).** What still keys by class: the
serving-law pool bundle (`ServingWalkKey.card_class`, `measure.scope.
of_walk`), `serving_projection`'s class check, `sol_law.cardBinding`'s
refusal, `class_cards` (Gallery walk cards and layouts),
`sweep_runtime.classWalk`, `warm.warm_walks_first`, and the stored measure
tables. The plan (R5.1, after the 3a design review):

A. **Identity by content.** If a card Y admits the whole domain D_X a
   walk on X recorded, Y's own walk records D_Y = D_X: a build reads the
   card only through its answerer and is deterministic in it, so Y
   answers every question X's build asked alike, asks the same next ones,
   and records the same set. So:
   * bundle id = h(card-free walk key, canonical D) — whoever walks first,
     in whatever order, writes the same bundle; remote writes are
     idempotent with no listing and no compare-and-set;
   * alias key = h(card-free walk key, canonical `CardEnvironment`) →
     bundle id. A reader on any SKU computes its environment, looks the
     alias up by key, and walks on a miss — writing exactly what a
     producer would have. Not by SKU (cards of one environment share), not
     by `CardClass` (retiring);
   * a bundle holds nothing per SKU: `layoutsByCard` and the capacity
     facts (HBM-dependent) move to records keyed (card-free walk key,
     SKU);
   * oracle: for every alias written, a fresh walk on that card records a
     domain whose canonical text equals the aliased bundle's (regression).
B. **Grids follow the residual.** Two environments admitting one D can
   leave different residuals (`(cc >= 100 ∧ B = 1, false)`: nothing on
   Hopper, `B != 1` on SM100), so which public points a law answers, its
   `outside`, and the measure tables' points are the residual's, D|E:
   the grid and `outside` are computed at read (`D.restrict(E)`, cheap),
   and a measure table is keyed (bundle id, canonical D|E). Pinning the
   `outside` points (stage 1b's residue) works on the residual too.
C. **The provider's card reads are recorded too.** `dispatch_for` takes
   the answerer: a row's provider asks the card through it, and a measure
   table's identity is (bundle id, D|E, canonical D′) with D′ the
   dispatch decisions its rows took; the alias value widens to the pair.
   The card leaves `ServingDeployment` (builds and dispatch take it as an
   argument; `holds_on`, `without_card`, `on_card` on the binding go);
   `shipped_precision` asks the reading card or is dropped. The record
   side has one minting gate — "record + reading card → the record read
   there" — sharing `walks_on`'s implementation: `cardBinding`,
   `serving_projection`, `_checkPoint` take its value.
D. **Retire** `class_cards`, `CardClass` as a key, `Card.walks_alike`,
   `refuse_unless_one_class`; `CardEnvironment` stays the vocabulary.
   `walkRecordSchema` → v13 (whole D, `walked_on`, no `card_class`, no
   per-SKU content); v12 records are void by version (no reconciliation);
   going live is a full re-warm and touches engine `.py`, so the push is
   asked first.
E. **Cost** is measured before building: walks per model over the
   default series, by class against by D, and the walks pinning
   `outside` points adds.

## Stage 3b in code (R6): records by content, classes by pointer

R5.1 A–E made concrete. The unit of content is one **layout** of a model,
not a model's whole class bundle: a class's layouts differ (a frontier
depends on the cards' HBM), and a bundle is immutable, so a bundle shared
by classes could never grow the layouts a later class asks.

**Two kinds of bundle.**

* A **content bundle** holds one layout's laws — plain decode, the
  speculating walk beside it, each law's measure tables by view — and
  nothing per card. Its identity is `of_walk(version, model, layout,
  card_class=None, …, anchor)` with the anchor's `content` the canonical
  text of three domains: the walk's whole recorded domain `D` (count and
  card decisions, every phase and the draft), the dispatch decisions its
  measure tables' rows took `D′` (C), and the residual those leave on the
  card it was walked on, `R = D.restrict(E)`. Two cards whose
  environments give the same `R` and contradict neither `D` nor `D′`
  read the same bytes, so whoever walks first writes the same bundle:
  writes are idempotent, no listing, no compare-and-set.
* A **class record** (the class bundle, keyed by class as today: `CardClass.
  key()` is the canonical text of the card environment, which equals it
  card for card, `test_gpu_specs`) holds, per layout, a pointer to the
  content bundle that answers it and that layout's per-SKU facts — its
  capacity on each card of the class (`capacity`, `draft_capacity`) — and,
  in its manifest, the class's plan (`cards`, `layoutsByCard`,
  `viewLayoutsByCard`).

**Card-free measure tables.** A table's points were the class cards'
served points; content shared across classes needs one point set: every
public point any card of the sheet serves at that layout (each card's
capacity facts decide), with the `max` rungs (`max_batch_rung`, powers of
two) of every card. A reader on a card reads its own points out of it.

**The provider is a recorded decision (C).** `dispatch_for` takes the
build's answerer; a row template records the card predicates its provider
read (`_RowTemplate.dispatch_domain`), and a table's `D′` is their union.
`ServingDeployment.card` stays the environment the producer's answerer is
built over; a reader asks the record, not the deployment.

**One record gate.** `sol_law.recordOn(record, card)` refuses a card whose
environment contradicts the record's `D` or `D′`, or leaves a residual other
than its `R`, and is the only road a card enters a record: `cardBinding`,
`serving_projection`, `_checkPoint` and the measure reader take its value
(it shares `WalkDomain.restrict` with `capacity.walks_on`). The class check
in `serving_projection` and `cardBinding` retires.

**The producer.** For a class and a layout: read the class records of the
model's other classes (known keys: the sheet's class representatives), and
reuse the first content bundle the class's environment admits with an equal
residual — writing only the class record (its capacity is a preparation,
no walk); else walk, write the content bundle under its own identity and
the class record. In one warm job (`_layoutLawsOnCards`) a class after the
first reuses the first's content when it admits it and walks otherwise.

**Readers.** `_readWalkRecord(class bundle, step)` follows the pointer and
returns the law with the class's capacity and its content digest beside the
class record's (a projection's identity covers both); the measure reader
reads the content bundle the record names. `walkRecordSchema` → v14 (every
key fresh); the producer facts and all reader surfaces otherwise unchanged.

**As built (R6.1, after the design review).** The pool layer does the
split (`sol_data.ServingLawPool`, the process's `sharedSolPool`): a writer
hands it a class bundle's records as before, it writes each layout's laws
as a content bundle (identity `of_walk(…, layout, card_class="domain:" +
contentDigest)`) and links them from the class bundle with the class's
card facts (`cardFacts`: `capacity`, `draft_capacity`); a reader of a class
record gets the law with its class's facts joined, its digest covering
both. A layout whose records are not all served laws (a refusal, an
error — HBM facts, the class's), or a pipelined one (its rows are the
stage a card's HBM binds), stays inline. `walked_on` is gone: which card
walked a law is no fact of it. The law's public points — its tables, its
`outside`, so `_plainAsks` — are every sheet card's (`sheetCards`), the
class record's capacity the class's cards'. The producer reads before it
walks: in one warm job a class after the first, and in a later job any
class whose sibling classes kept the layout (`_siblingLaws`), takes the
laws where they are right on its cards (`sol_law.servingLawOnCards`, through
`recordOn`) with its own card facts (`_lawCardFacts`, a preparation) and
walks nothing. `dispatch_for` asks the card only through an answerer
(`answers=` is required; `holds_on` and `CardEnvironment.holds` are gone).

**Cleanup (batch A).** Three corrections to the above, as built:

* *The record's card facts are one key.* `_lawCardFacts` hands over
  `{"cards": {capacity, draft_capacity}}`; the pool moves that key (the
  content bundle holds the record without it, the class link holds it),
  with no list of field names to split by.
* *Two gates, not one.* `recordOn` asked two questions — are the laws right
  on this card, and does this record state this card's facts — and the
  producer asked it of a sibling class's record, which by construction
  states another class's facts: every sibling read was refused (Llama-3.2-3B
  B200 off B300: 0 of 7 layouts), and each class walked again. The oracle
  above compared bytes, which a class walking its own also keeps, so it
  could not fail. Now `_lawOn` answers the first (domains and residual) and
  `recordOn` is the facts check plus `_lawOn`; a producer asks `_lawOn`
  (`servingLawOnCards`), a reader of numbers `recordOn`; `_lawOn` hands
  over the content without `cards`, so no caller reads another
  environment's facts off it. (ad0f3c7c3 put the facts check on "the one
  road a card enters a record" — one function with two kinds of caller,
  each asking a different question: one entry per question, not one
  function for the system.) The oracle counts
  walks: one per layout, not one per class.
* *One choice of kept walk.* Of several kept walks right at a point, every
  keeper reads the one `domain.first_right` names — the first in
  `WalkDomain.canonical_key` order (most pinned counts, then canonical
  text) whose domain the card's environment does not contradict and whose
  residual admits the reader's point: `Cell.serving`, `ContextAnchors`
  (it used to take the first walked), `_class_overlay`; a producer orders
  kept records by the same key (`sol_law.lawDomain`). The Gallery's request
  path walks with the warm's producer (`_layoutLawsOnCards`, the view's
  class alone, sibling classes' kept walks read at the producer's HBM
  fraction), not with `_layout_laws` beside it.

**Reviews of batch A** (object `01daa6bfe`; archived in
`/scratch1/ha_reviews_archive/dispatch_dependencies/`). *grok, implementation:
signed*, no must-fix — sibling reuse measured (Llama-3.2-3B TP2: B200 off
B300's content with its own `cards` equals its own walk through the Gallery
restamp, 27 points, 161946 bytes field for field); mutating the producer back
to `recordOn` turns both counting tests red. Observations taken: a test
double in `test_serving_projection_cache` still wrote top-level `capacity`;
`_recordCovers` passed a record with no `cards` (now it reads them, no
pass); `lawDomain`'s `.get` default (now `record["phases"]`, refused laws
filtered first, `_served`). *claude, design: signed*, three must-fixes, all
in batch B's commit: `_lawOn` hands over the content without `cards`;
`PendingEstimate.admits` is its `domain` (one answer), and
`test_sweep_parity` asserts a reuse happened; a default-set unit test of the
two gates with no walk (`test_law_gates`, red when the producer asks
`recordOn`). Before batch B: B1 and B2 below. Suggestions taken:
`WalkDomain.pins` → `numbers_taken` (it clashed with `Workload.pins`),
schema v15, the B3 rule written down.

**Cleanup (batch B).** Plan items C and D, as built: card classes are
retired, and the card leaves the binding.

* *No card class.* `framework_bindings.CardClass`, `card_class`,
  `card_dispatch_facts`, `Card.klass`, `Card.walks_alike` and
  `Card.refuse_unless_one_class` are deleted. A card's structural facts are
  its environment (`CardEnvironment`: `cc`, `device_<d>`, `peak_<f>`, the
  variables a build's recording answerer asks; `Card.environment`), and a
  store of walks is partitioned by `CardEnvironment.key()`
  (`ServingWalkKey.card`, formerly `card_class`; `measure.scope.of_walk(
  card=)`). Whether a walk is right on another card is the decisions it
  recorded alone (`WalkDomain`; gates `capacity.walks_on`, `sol_law._lawOn` /
  `recordOn`; choice `domain.first_right`), and a layout's laws are stored
  once by content (`contentDigest`, `ServingLawPool`), so the cards of two
  environments share a walk where it is right on both. What used to say
  "class" says what it names: `parallel_sweep.class_cards` →
  `environment_cards` (the cards of a series sharing one environment, most
  HBM first — the cards one bundle states facts for), `class_frontier_layouts`
  → `frontier_layouts_on`; in the Gallery `_ClassBundle` → `_CardBundle`,
  `_layoutLawsOnClasses` → `_layoutLawsOnCards`, `_siblingClasses` →
  `_siblingBundles`; `capacity._class_overlay` → `_kept_overlay`; in the
  warm `warm_by_class` → `warm_walks_first`, `ensureClassWalks` →
  `ensureCardWalks`; `sweep_runtime._mergeClassCards` → `_mergeBundleCards`.
* *The card is an argument, not a field of the deployment.*
  `ServingDeployment.card`, `FrameworkBinding.on_card` / `without_card` /
  `card_environment` and `step_eval._card_of` are gone: a binding states
  what the request decides, and every build that dispatches on a card is
  handed it — `Framework.of(binding, schemes, card)`, `Cell.serving(…,
  card)`, `pipeline.analyze(gpu=)`, `DeploymentContext.card_environment()`.
  The API routes `/fusion/fired` and `/inference/compute-graph` now pass the
  chosen GPU as `gpu=` to `analyze`, so their rows are priced on that card;
  they used to dispatch on it through the binding but price on no card —
  two answers to "which card is this" in one response.
* *A bundle key is built of the view's own facts* (design review A, B1).
  `_Stored.serving_key(view)` keys by `FrontierView.walk_facts()` and names
  no bundle for a view whose facts are not the producer's (another HBM
  fraction): the five `keeps_walk()` guards its callers had to remember are
  gone — a reader gets None, not another fraction's content.
* *One grouping* (B2). The environment's key is the one statement of "these
  cards ask every build alike": the bundle key, `environment_cards` and the
  warm's and Scaling's groupings read it; a producer taking another
  environment's laws asks `_lawOn` of every card it states facts for, not
  of one standing for them (`servingLawOnCards`).
* *Verify width 1 is a walk of its own on the estimate road* (B3). A step's
  walk identity is `Workload.walked_as_number`: width 1 is the number,
  every wider width the symbol, so `ContextAnchors` reads a width-1 context
  only off a width-1 walk (`_CapacityPreparation.walks_alike`). The Gallery
  reads plain decode off the speculating walk where its domain admits width
  1 (`_plainAsks`), an exception oracle 1 vouches for (equal rows); it is
  not a second rule for the estimate road.

**Reviews of batch B** (object `f7d80742a`; archived beside batch A's).
*grok, implementation: signed*, no must-fix — Llama-3.2-3B TP2 on H100 at
the batch-A base and at this commit, Gallery restamp: 22 points, 0 diffs (the
identity differs only in the schema, `card_class` → `card`, and the key
text); the reuse assertion in `test_sweep_parity` goes red when `admits` is
always False. Observations taken: `Framework.card`'s default, the leftover
class names. *claude, design: signed on condition*, three must-fixes, all
in the follow-up commit (the first was required before any push):
1. *The dispatch card was still derived from the key's card.* The field was
   split but `build_deployment_context` derived `card` from `gpu_sku`, and
   the Kernel Bench plan keys with `gpu_sku=""`: 13 of Llama's 22 H100
   prefill rows were dispatched `no_active` (FA3, cuBLAS, the vLLM norms).
   Latent — a job carries the key, not the provider — so nothing turned red.
   `build_deployment_context` now takes `card` as its own required argument
   (the plan passes its card, `cli_bench` passes `UNKNOWN_CARD`, the
   overlay the walk's), the `card_environment()` alias and the plan's
   `deployed` proxy are gone (the plan deploys only the binding it fetched
   itself), and `tests/kernel_bench/test_plan_dispatch_oracle.py` compares
   the plan's providers with the estimate's on H100 row for row (red when
   the plan dispatches on no card).
2. *No card is said, not defaulted.* `pipeline.analyze(gpu=)` and
   `serving_layers(gpu=)` are required keywords (102 test calls now say
   `gpu=None`), and `Framework.card` has no default.
3. Renames: `groups`, `bundleKeys`, `_KEPT_OVERLAYS_MAX`,
   `test_gallery_frontier_environment_walk.py`, test docstrings and
   comments (the reuse rule in `test_sweep_parity`'s module comment said
   another class's card walks for itself; now it reads another's walk
   where it answers alike).
Suggestions taken: `serving_key` asks `keeps_walk()` (one judgement);
`/fusion/fired` refuses `NoPeakForDtype` with a 400. Item 6 follows the
review's plan (§5): baseline `ad0f3c7c3` against this, cold caches, walk
counts by reuse kind, environments vs. domain classes, storage, the first
and last landing drawings, peak RSS — and the landing time measured apart
from the walks the landing card needs before any scheduling change.

**Cold warm, measured (item 6, 2026-12-04).** One full `warm_caches` of the
63-model corpus on 12 workers, from empty caches:
Gallery walks 3 h 24 m (189 of 189 environment bundles), Scaling walks
1 h 56 m (315 of 315), the view chains 33 m 43 s, and the sweeps stage
stopped by hand at 50 of 63. The landing card's first drawing lands 5 h 31 m
in and its last at 5 h 42 m, while that card draws all 63 models in
11 m 12 s: the view chains wait behind every walk. Nothing is changed for
it — the warm runs offline and production installs the artifact, so those
hours are release wall-clock, not a user's latency — but **5 h 31 m is the
floor on a hot fix**: every engine-hash change invalidates the pool, and
nothing can be published before a warm of that length.

Reuse is near its floor: one model's 34 layouts over 3 environments walk
40 times, not 102 — 1.18 walks a layout against a floor of 1.0. What is
left to measure is not the reuse rate but the point set: of 10251 layouts
held, a Gallery view draws 8487, and the other 1764 are the ladder's; that
83% is a count, not a cost, until each of those 1764 is sorted into "needs
its own walk" and "is a point on a walk already taken". The second thing to
measure is walks against content buckets (`contentDigest`): where the
buckets are fewer than the walks, some recorded dependency refuses a card
whose rows it does not change, and that is a locatable defect rather than a
budget. Both are computable from the bundles item 6 already wrote.

**What a release keeps of the pool.** A release ships the bundles its code
can READ — the environment bundles whose manifest is this schema's and out
of which some record answers, plus the content those records link
(`ServingLawPool.liveKeys`) — and the release box then deletes the rest
(`prune`, run after the publish and the verify: the publish filters for
itself, so pruning is the box's disk and no part of making a release).

The judge is the reader, not the manifest. A manifest states the record
schema and the producer's facts, and neither moves with the ENGINE version,
while a record answers only the code that computed it. So an earlier
engine's bundle has a valid manifest and not one readable record: judged by
the manifest alone it shipped whole while the content it linked — which no
record of it could name — was pruned beside it. The oracle for this goes
through a reader rather than the directory: install the archive and read
every record of every shipped bundle back.

One follow-up the reviews recorded and this work has not done:

* `ServingLawPool.prune` refuses only when nothing is live, which makes "is
  anything live" the proxy for "did the warm finish" — and `warm_caches`
  exits 0 when any model succeeded. Moving the prune after the publish
  bounds the damage to the release box's own disk (the previous engine
  version's bundles, local only — production pulls its own version's
  artifact, and a published version is restored by pinning
  `HA_SOL_POOL_ARTIFACT` and pulling, not by warming again). The rule
  should still read the warm's own declared coverage per engine version,
  which `prune`'s refusal, `publish`'s live set and `release.py verify()`
  would then all read instead of a directory predicate.
* `MemoryBackend._grown` is consumed at `put`. A tier is within budget as
  of its last put; a long-lived server puts least often, so that is where
  uncounted growth would show first.

**Oracle.** A class record that points at another class's content bundle
yields, through every reader (Gallery restamp, Scaling projection, measure
lookup), what that class's own fresh walk yields — field for field, for a
pair that shares (Llama-3.2-3B B200/B300 — not H100/B200: H100's
attention provider is FlashAttention 3, gated at [9.0, 10.0), which the
tables' `dispatchDomain` records), one that shares with a residual
(Qwen3.8-Flash-Next sglang Hopper/SM100: `R` differs, so it must not), and
one that splits (Kimi-K3 vLLM). Built: the sharing pair and the
order-invariance oracle (`test_shared_sol_walks`), and the refusal of a
card the record's domain contradicts (`test_sol_law`).

## Readers

The one rule: `WalkDomain.admit(env)` (above). Consumers:

* **Gates** (stage 1a): `ServingLayers.at`, `batch_sweep.rows_at`,
  `sol_law._checkPoint`. A walk at verify width 1, the number, reads no
  other width (`Workload.walked_as_number`).
* **Gallery / pool** (stage 1a): one walk per layout on the walk card at a
  speculative width; its producer publishes the public points its domain
  leaves out (`outside`, with the dependencies each takes otherwise). Plain
  decode is walked at width 1 beside it when a left-out plain point's
  dependencies read the width alone (`_plainAsks`), or when the speculating
  walk serves nothing (its draft refused) — plain decode never rests on the
  draft. Records: the law that answers plain decode (`record_name`), the
  speculating one when separate (`speculating_record_name`), each law's
  measure tables one record per view (`measureViewRecordName`). The pool's
  facts (`ServingWalkFacts.producer`) state what every record *answers*;
  each record states what it was walked at (`verifyWidth`, `speculative`).
  Which records a bundle holds is a function of its domain.
* **Points a batch dependency leaves out** (stage 1b): walked with the
  batch pinned by every direct road; the Gallery's stored grids still leave
  them out (`outside`), and a projection that meets one walks directly.
* **Cards** (stage 3): a reader keys by card class as today; the producer
  writes an alias record "class X → bundle of answer set D", D canonical so
  duplicate writes are idempotent; reads take `admit(card, point) ->
  Admitted` only. Warm walks a model's first card, then only admits and
  aliases the others (no manifest scan: the remote tier has no listing, and
  parallel class chains would race).

## What does not change

* The law, the rows, the fusion plans and bindings, the precision profile.
* Price facts (HBM, bandwidth, node size) stay substitutions, never
  dependencies; `parallel_sweep`'s `tp_max = gpus_per_node` changes which
  layouts are enumerated, not a layout's rows.

## Oracles

A structurally different road to the same rows, per claim:

1. **A speculating walk read at width 1 is the width-1 walk** (stage 1a,
   regression, parametrized over Gallery models): the stored
   `PointMeasure` (every keyed op in order, shape, dtype, Kernel Bench key)
   and the SOL time at every public plain point. First case: GLM-5.3-Flash,
   whose `n_verify`-gated kernels this deployment does not dispatch.
2. **A left-out point is really another walk** (stage 1a): Kimi-K3's
   speculating walk takes `Eq(s_verify, 1)` false, and the Gallery's plain
   point equals a direct width-1 walk with `fused_kda_decode`.
3. **Reuse across cards is exact** (stage 3, per model × card pair): a
   card that reuses another's walk has the rows a fresh walk there has (op,
   order, `act_dtype`, `converts`, fused members, `dispatch.impl_id`, the
   Kernel Bench plan's keys on that card). Pairs: Kimi-K3 vLLM H100 →
   RTX-4090 (same peaks, cc 9.0 vs 8.9; default-set first case), Kimi-K3
   sglang H100 → B200 (launch candidates), an FP8 checkpoint without a
   launch H100 → A100 (peak column), BF16 Llama vLLM H100 → B200 (reuse
   happens; `dispatch_for` re-asked).
4. **Non-interference** (stage 2): for a kept walk, change every card fact
   it did not record (cc across 8.9 / 9.0 / 10.0 / 10.3, peak columns it
   did not ask) and rebuild its serving layers: the rows do not change.

## Cost and what it buys

* Gallery: one walk per layout, plus a width-1 walk only where the domain
  says so (Kimi-K3, or a refused draft).
* Cards: today 3 classes over the Gallery's 7 cards (H20/H100/H200,
  B200/GB200, B300/GB300) and 5 over the Scaling sheet's 15. After stage 3, a
  model whose walk depends on no card fact walks once for all of them.
  Note the eval walk is already shared across cards; what repeats per card
  today is the serving build, the rows and the law.

## Rulings on R1's open questions

1. One owner, no double writes: settle answers deployment keys only; card
   keys only through the answerer; `unavailable_launches` and the dispatch
   report read both.
2. Kernel Bench plans per SKU (`kernel_bench/plan.py`) and stays so; oracle
   3 checks the plan's keys on a card equal the reused walk's.
3. Record every peak family the resolver asks up to and including the one
   it picks, and every question a row carries the answer of (the
   launch-selector gaps, `launch_gaps`); none else.
