# HuggingArch Technical Design

This is the deep-dive technical document for HuggingArch. It explains how the
spec system, the evaluation core, the validation system, the quantization
model, and the agentic spec-generation pipeline work, and what design
trade-offs they make.

If you are new to the project, start with the [project README](../README.md)
for the pitch, quickstart, and feature overview, then come back here for
the deep dive.

## Contents

1. [Spec system: Primitive / Component / Model](#1-spec-system-primitive--component--model)
2. [Evaluation core](#2-evaluation-core)
3. [Information sources](#3-information-sources)
4. [Validation: gates and diagnostics](#4-validation-gates-and-diagnostics)
5. [Quantization](#5-quantization)
6. [Agentic spec-generation pipeline](#6-agentic-spec-generation-pipeline)
7. [User-facing surfaces](#7-user-facing-surfaces)
8. [Spec authoring contract: naming convention & dtype matching](#8-spec-authoring-contract-naming-convention--dtype-matching)
9. [The compiler lens](#9-the-compiler-lens)

---

## 1. Spec system: Primitive / Component / Model

HuggingArch organizes every model into a **three-layer op system** —
primitive op, component (compound op), and model — with each layer carrying
its own grammar and responsibility boundary.

### 1.1 Primitive ops

`OpSpec` and `OP_REGISTRY` live in `backend/arch/ops_base.py`; the built-in
ops are registered with `register_op(OpSpec(...))` in
`backend/arch/ops_declarations.py`, and `backend/arch/ops.py` is the lookup facade
(`get_op`, `is_primitive`, …). Each primitive carries a parameter-count
formula (`params_fn`), a FLOPs formula (`flops_fn`), a shape specification
(`shape_kind`, plus a hand-written DimMap for an irregular case; see §2.3),
and the weight tensors it stores (`tensors=(TensorDecl(".weight", …),
TensorDecl(".bias", …, when="bias"))` — the one declaration every weight
name and byte count is derived from). The formulas are not strings — they are
sympy `Symbol`-based lambdas, so `linear` returns
`2·B·s_ctx·in·out + B·s_ctx·out·bias` directly. An `OpSpec` also declares how
it couples across ranks (`couples_on` / `axis_use`) and, for attention ops,
per-query KV-accounting hooks.

There are currently about 100 primitives, covering: linear-algebra and
attention math (`linear`, `embedding`, `rmsnorm` / `layernorm`, `rope`,
`attention_score`, `softmax`, `attention_apply`); an activation family
registered from a single generator (`silu`, `gelu`, `relu`, `relu_squared`,
`sigmoid`, `tanh`, `softplus`, …); zero-FLOP view ops (`view_split`,
`view_merge`, `transpose`, `permute`, `slice`, `concat`); attention-variant
and state-space kernels (`swa_*`, `dsa_*`, `mamba2_scan`, `gated_delta_rule`,
`conv1d`); positional and multimodal ops (`mrope`, `rope_2d`, `xdrope`,
`patchify`, `spatial_merge`, `conv2d`); routing and selection (`topk`,
`hash_route`); Hyper-Connection mixing (`hc_mix`, `hc_split_sinkhorn`); and the collective-communication ops the parallelism model injects
(`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, and the
pipeline's point-to-point `send_recv`).

The global registry is maintained in code because its FLOPs / params formulas
and Python-only shape or cache laws are shared contracts. A model spec may add
an atomic, schema-limited `custom_ops` declaration; composite structure still
belongs in components. Human-readable head reshapes such as `head_split` /
`head_merge` are **not** primitives — they are library components (§1.2) that
wrap a `view_split` / `view_merge` with a `transpose`.

### 1.2 Components (compound ops)

This is the layer that absorbs model-structure diversity. Each component is a
YAML file living in one of **three tiers**, where the directory *is* the tier
declaration (no extra field or tag):

- `backend/arch/components/library/` — general-purpose topologies reused
  across models (GQA, MLA, SwiGLU, MoE, sliding-window attention, …). Grows
  continually as new models are added.
- `backend/arch/components/adapters/` — thin binding / `module` /
  `inner_modules` shims tailored to one model family, handling
  checkpoint-naming differences (`wq` vs `q_proj`, stacked-Parameter experts
  vs `ModuleList` experts) without introducing new graph nodes.
- `backend/arch/components/drafts/` — the sandbox tier for components an
  agent generates during spec generation. Drafts are parsed at load time but
  do **not** enter the global namespace; a draft is visible only to a spec
  that lists it in a top-level `drafts:` field (see §6.7), so a broken draft
  cannot pollute other specs.

Each component describes a **DAG**:

- A component with one formal input does not declare `inputs`; that formal
  is named `x` inside the component. Author `inputs` only for a different
  interface. Repeating the default as `inputs: [x]` is a load error.
  `outputs` names the tensors exposed to the parent.
- `graph` — DAG nodes. Each node's `op` field can name a primitive **or**
  recursively name another component, supporting unlimited nesting.
- `in:` per node — declares which upstream nodes feed the node. The engine
  follows these edges to propagate shape (see §2.3).
- `dims` per node — local dim bindings (e.g. `out: "n_heads * d_head"`) that, together
  with the propagated upstream shape, drive sympy evaluation.
- `chain` / `repeat` / `active` (on a graph node) — copies of one node.
  `chain: N` runs the copies in sequence: copy *i* reads copy *i−1*, and a
  reader of the node sees only the last (a vision tower's block list, a fold
  such as MiMo's speech-bank accumulator). `repeat: N` places the copies side
  by side: every copy reads the node's own `in:`, and a reader sees all of
  them (a shared-expert bank); `active` is its FLOPs multiplier where only
  some copies run per token. The two arrangements cost the same FLOPs,
  parameters and storage and differ only in the bytes on the edge leaving the
  node, which is why the arrangement is declared rather than inferred; a node
  may not declare both (`schema/graph.py`). Routed expert banks are written as
  a leading expert axis instead ([MoE expert axis](moe_expert_axis.md)), and
  `repeat:` remains only on shared-expert banks.
- `params` — parameterizable slots that let an attention type / FFN type /
  norm type be injected by the caller (component as a role).
- `cache.family` / `cache.entries` (attention components) — declare the
  KV-cache topology: which graph values persist, their optional dtype override,
  the cache-family label, and — for each recurrent state — the node that
  carries it and its `shape` (the state's axes, outermost first; its size is their product).
  Every entry also states `edge_kind`: `cache` for a per-token node slot,
  `state` for a fixed recurrent state; its reads and writes carry that kind.
- Repeated stacks declare each stream's `edge_kind`, and the components at
  its boundary declare matching `read_kinds` / `stream_out_kinds`. A hidden
  state is an activation; a shared DSA selection is a mask; a shared KV row
  is a cache.
  The per-node storage *law* is not a component field; it is
  resolved from graph op laws (the node, subcomponent output, consumer, or
  attention anchor) — see
  [KV Cache Storage](kv_cache_storage.md) for the full model and its
  cross-check.
- `attn_variant` — optional compute-flavor label, written only when it
  differs from `cache.family` (for example MLA cache + DSA compute).
- Component claims live only in
  `backend/arch/claims/components/<identity>.yaml`, outside the executable
  component YAML; the loader attaches them by identity to the standalone
  component or model-inline block of that name, and an `axioms:` key in a
  component YAML, draft, or inline block is a load error. The validator judges
  the claims against the cache each call of the component grows in the model's
  own analysis; `src` citations are human-reviewed, not fetched or verified
  mechanically.

Example: `gqa_attention.yaml` (abridged — `k_proj` / `v_proj` mirror `q_proj` with `n_kv_heads`)

```yaml
role: attention
description: "Plain Grouped-Query Attention with no QK-norm. Llama, Qwen2, Mistral."
cache:
  family: GQA
  entries:
    - { node: k_rope, kind: kv }
    - { node: v_split_heads, kind: kv }
graph:
  q_proj:
    op: linear
    in: x
    dims: { in: d_model, out: "n_heads * d_head", bias: Qb }
    weight_axes:
      - placement_by_symbol:
          n_heads: { world: attention, parts: n_heads, fit: replica_cells }
          n_audio_heads: { replicated: true }
      - { replicated: true }
  # k_proj, v_proj: the same, counted in n_kv_heads
  q_split_heads:   { op: head_split, in: q_proj, dims: { n_heads: n_heads, d_head: d_head } }
  k_split_heads:   { op: head_split, in: k_proj, dims: { n_heads: n_kv_heads, d_head: d_head } }
  v_split_heads:   { op: head_split, in: v_proj, dims: { n_heads: n_kv_heads, d_head: d_head } }
  q_rope:          { op: rope, in: q_split_heads, dim: d_head }
  k_rope:          { op: rope, in: k_split_heads, dim: d_head }
  qk_score:        { op: attention_score, in: [q_rope, k_rope], dims: { n_heads: n_heads, d_head: d_head } }
  softmax:         { op: softmax, in: qk_score, dims: { n_heads: n_heads } }
  attn_apply:      { op: attention_apply, in: [softmax, v_split_heads], dims: { n_heads: n_heads, d_head: d_head } }
  o_merge_heads:   { op: head_merge, in: attn_apply, dims: { n_heads: n_heads, d_head: d_head } }
  o_proj:
    op: linear
    in: o_merge_heads
    dims: { in: "n_heads * d_head", out: d_model }
    weight_axes:
      - { replicated: true }
      - placement_by_symbol:
          n_heads: { world: attention, parts: n_heads, fit: replica_cells }
          n_audio_heads: { replicated: true }
outputs: [o_proj]
```

Notable properties:

- `role: attention` declares how the component is attributed and which slot it normally fills in a parent
  block template. Every role or slot name — a component's `role:`
  (`BlockGraph.role`), a model's `components:` slot, a call-site override
  (`GraphNode.role`) — is classified exactly once in
  `backend/arch/roles.yaml` (about twenty names in six kinds: attention, ffn,
  memory, norm, residual, wrapper), and the schema and `SpecLoader` reject a
  non-empty name the registry does not classify. A role may `refine:` a
  broader one (`attention_swa` refines `attention`), so a rule that selects
  `attention` — a `quant_context.per_role` entry, a precision rule — reaches
  it too. The schema permits an omitted
  role for utility sub-components (compressor, indexer, `head_split`, ...);
  missing attribution on a weight-bearing component is a structural warning,
  not a load error.
- `graph` is a dict, not a list — each key is a node name; values reference
  one another by `in:` to form the DAG. `op: head_split` / `head_merge` here
  name **library components**, not primitives (see §1.1).
- `dims` values are sympy expression strings: `out: "n_heads * d_head"` is parsed into
  a symbolic product, not a string concatenation.
- Sharding is declared in two places. Which parallelism *may* divide a
  dimension is a property of the dimension (`kind` / `shardable_by` in
  `backend/arch/dims.yaml`); which one actually splits each stored weight axis
  is declared on the node (`weight_axes`): `q_proj` splits its output axis by
  head (column-parallel), `o_proj` its input axis (row-parallel), and `fit`
  says what happens when the head count does not divide the degree. Activations
  declare nothing — their per-rank shape follows from the dims. See
  [parallelism](parallelism.md).
- `cache.entries` / `cache.family` tag the KV-cache topology. The K entry is
  `k_rope`, the post-RoPE value that is stored, even though attention consumes
  the same node as an input. `attn_variant` is only declared when compute flavor differs from
  that topology. Adding a new linear-attention family is one cache declaration that
  all downstream tools then recognize.
- The claims file `claims/components/gqa_attention.yaml` pins a growth-law
  expectation: at each call of the component the validator checks that the
  engine's per-position KV total equals `2·n_kv_heads·d_head` in that call's
  dims (see §4).
- `bias: Qb` makes "QKV bias on/off" a parameterizable dim — the model spec
  passes `Qb=0` or `Qb=1` to reuse the same component.

The whole graph is a standard `q_proj → head_split → rope → attention_score →
softmax → attention_apply → head_merge → o_proj` GQA flow. The component
system is open: MQA is `n_kv_heads=1`, MHA is `n_kv_heads=n_heads`, partial-RoPE is a variant that
swaps the `rope` node. New models compose like this.

### 1.3 Model spec

Defined in `SpecDocument` (`backend/arch/document.py`). Describes: how
many block templates this model has, which template each layer instantiates,
which component fills each slot inside the block. e.g. `qwen2.yaml` uses one
`block` template plus `components: {attention: gqa_attention, ffn_dense: swiglu_ffn}`,
and `repeat: n_layers` expands the backbone; a hybrid model (some layers
MLA, some SWA) selects a template per layer with `per_layer: {assign, map}`
on the repeated stack.

`SpecDocument` is the authoring schema and only that: every field in it is one a
person types, `extra="forbid"` so a misspelled key is an error naming the key,
and `per_layer: {assign, map}` has a type of its own rather than an ad-hoc
read inside the loader. `SpecLoader.lower()` takes it one way to `ArchSpec`
(`backend/arch/schema/`), the assembly product the engine reads: the
block graphs that came out of binding components into slots, the transitive
component closure, the role map. Nothing downstream re-reads the document to
reach its own conclusion.

Minimal example:

```yaml
# models/qwen2.yaml — coding agent only needs to write this
match:
  model_type: [qwen2]

components:
  attention: gqa_attention
  ffn_dense: swiglu_ffn
  norm: rmsnorm
  block: pre_norm             # block pattern: norm→attn→residual→norm→ffn→residual

dims:
  d_model: config.hidden_size
  n_heads: config.num_attention_heads
  n_kv_heads: config.num_key_value_heads ?? n_heads
  d_head: config.head_dim ?? "d_model // n_heads"
  Qb: "1"
  d_ffn: config.intermediate_size
  n_vocab: config.vocab_size
  n_layers: config.num_hidden_layers
  s_max: config.max_position_embeddings   # the published context length

model_inputs:
  input_ids: { kind: tokens }

checkpoint: { root: model }               # tensor names live under `model.`

model:
  - { name: embed_tokens, op: embedding, inputs: [input_ids], boundary_role: input_embedding, dims: { n_vocab: n_vocab, d_model: d_model }, weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }] }
  - { name: layers, repeat: n_layers, template: block, inputs: [embed_tokens], streams: { hidden: { carries: true } } }
  - { name: norm, op: rmsnorm, dim: d_model, weight_axes: [{ replicated: true }], inputs: [layers] }
  - { name: lm_head, op: linear, checkpoint: { path: lm_head }, boundary_role: output_head, dims: { in: d_model, out: n_vocab }, weight_axes: [{ world: attention, parts: n_vocab, fit: pad }, { replicated: true }], tied_weight: { to: embed_tokens, when: config.tie_word_embeddings }, inputs: [norm] }
```

### 1.4 Model-layer expressiveness boundary

The currently supported scope is **decoder-only (multimodal) LLMs**. The
model layer is **an ordered list whose dataflow is authored** — a
deliberate scope contraction. Understanding the boundary is useful for spec
authors and for anyone extending the system.

**Edges are `inputs:`.** `model:` is an ordered array, and every entry
that reads something names it: `embed_tokens` reads `input_ids`, `layers`
reads `embed_tokens`, `norm` reads `layers`, `lm_head` reads `norm`. Only a
zero-input op (a parameter, a buffer) names nothing. The names bind to the
reader's formals by position, one to one:

```yaml
- name: language_model.model.norm
  op: rmsnorm
  dim: d_model
  inputs: [language_model.model.layers]
- name: language_model.model.output_attn_res_norm
  op: rmsnorm
  dim: d_model
  inputs: [language_model.model.norm]
```

**What the model receives is declared.** Token ids, images and audio clips
come from outside the graph, so no node produces them; each is a
`model_inputs:` entry, read by name like a layer. Token ids are
`{ kind: tokens }`, one id per prompt position, as many as the step's
`s_ctx`. An image declares its own axes — `pixel_values: { kind: image,
axes: [n_img, img_h, img_w] }`, images per request and the size the processor
hands the tower — and an audio clip `{ kind: audio, axes: [n_aud, s_audio] }`;
the workload gives them (`Workload.media`). An image is read by a `patchify`
layer citing the processor's patch size and resize factor, so its rows are
its patch grid, one attention segment per image. Each encoder runs in its
own phase, `encode`, whose binding holds the media axes and none of the
language model's step; the language model's prefill and decode do not walk
the encoders. The rows an encoder hands the language model are declared
where they land: every edge into the language model states `prompt_slots:
{ domain: <media input>, defines: true | false }`; the positions a request's
media fill are each defining edge's rows, reported on the encoder's side. The
language model's step is its own text workload: its handoffs carry no rows,
no prefill or decode number moves with the media, and an encoder's weights and
activations are the encoder's accounting, none of the language model's
capacity. The estimate prices each encoder's step over the request's media on
its own (`encode`), beside prefill and decode and never inside them; the
Inspector shows an encoder's FLOPs per media item as an expression in the
item's axes. A raw image's processed size comes from the model's own
processor configuration (kept in its snapshot), resized by the rule of the
processor class it declares. A video is `[n_vid, vid_frames, vid_h, vid_w]`,
cut into temporal patches (the last frame repeated to a whole patch), by the
same `patchify` that cuts an image, a video of one frame. A module the forward
runs again on another input (a model's videos through its image tower,
Step-3.7's crops through its vision model) is a `call:` of the layer that
declares it: the loader writes the call out as that layer under the call's
name, and every weight it reads is the called layer's, stored once. One walk
binds one size per media input; a request whose items differ in size is
refused. Where each axis lives follows from its
place in the tensor: the batch is the request owner's, text rows take the
sequence cut, an encoder's rows arrive whole, a width is whole. An input that
nothing produced and nothing declares is refused, not read off an op's
signature.

A repeated stack hands its value from one iteration to the next through
the stream it carries (`streams: { hidden: { carries: true } }`);
every other value that crosses layers is a stream too (see
`backend/arch/DESIGN.md`, "Cross-layer wiring").

Constraints:

- `inputs:` only allows references to **earlier entries** — earlier
  top-level layers, earlier siblings inside a group, an appended stream
  an earlier stack declares, or a model input. The `ArchSpec` validator in `schema/` rejects
  forward jumps, self-references, and cycles, keeping model-level dataflow
  acyclic.
- This field is model-level dataflow and selects the inbound tensor the
  evaluator hands the layer. It does not change a layer's declared
  parameter formula by itself; downstream shape-derived values follow the
  selected input's shape.

**Visual collapsing of periodic interleaving.** Hybrid models often follow
"every N layers, X layers of template A and Y layers of template B" cycles
— e.g. Qwen3-Next's `(linear×3 + full)`, GPT-OSS's `(SWA + GQA)` two-cycle
alternation. `find_periodic_span()` in `backend/rendering/_periodic.py` and the
cycle emitter inside `layout_assignments_in_order()` in
`backend/rendering/_layout.py` detect the longest periodic
pattern and fold it into a single "× N cycles" container card. Detection
requires period ≥ 2, ≥ 2 full cycles, and ≥ 2 distinct templates. This is
a **rendering-layer** transformation only — schema semantics are unchanged
and authored `per_layer: {assign, map}` has already lowered to the internal
layer-index-to-template assignments used by this renderer.

**Why not arbitrary DAG?** Not a technical limitation; the cost is
elsewhere. Arbitrary DAG drags in encoder-decoder (T5 / BART), cross-stack
attention, multi-stack speculative decoding — each requires not just spec
schema changes but **proportional complexity in the inference analyzer, KV
cache modeling, and parallelism semantics** (e.g. encoder KV is produced
once and broadcast globally; decoder KV is per-step — different
mathematical objects).

To keep the system convergent, HuggingArch currently scopes "analyzable
models" to **decoder-only (multimodal) LLMs**. This covers the vast
majority of recent and near-future releases. VLMs follow vision tower +
projector + decoder-only LLM and fit into the existing model-layer with
`group:` nesting. True encoder-decoder and Mixture-of-Depth are out of
scope and require independent schema / analyzer extensions; not on the
roadmap.

This boundary lets the four subsystems (op schema, symbolic eval,
verification, inference analyzer) preserve simple invariants — "every layer
produces per-token KV", "layer index uniquely maps to one block template" —
which is what enables HuggingArch to converge as the model landscape keeps
moving.

---

## 2. Evaluation core

HuggingArch's value isn't just numbers — it's **explainable formulas**.
Hovering any value reveals the symbolic expression behind it. This requires a
unified algebra running through all three op layers, and one evaluation core
producing every number.

> This section summarizes the core. For the full treatment — SpecIRTree /
> Program / Analysis, the four kinds of layer, derived traffic, and per-rank
> evaluation — see the
> [Evaluation model deep dive](evaluation_model.md).

### 2.1 Canonical dim symbols

Centrally registered and documented in `backend/arch/dims.yaml`: model
symbols include `d_model`, `n_heads`, `n_kv_heads`, `d_head`, `d_ffn`,
`n_vocab`, `n_layers`, and the architecture-specific descriptive names in that
file; a spec may declare a symbol of its own under `dim_symbols:`. Some
dims are supplied by the engine from the request rather than bound by the
model: `B` (the batch per rank), `s_query` (the step's query length —
`input_tokens − prefix` in prefill, `n_verify` in decode: 1, or the draft
length under speculative decoding), `s_past` and `s_kv`. Op templates write
the residual sequence axis as `s_ctx`; it is a lookup alias of `s_query`,
not a second dim. `s_max` is the model's published context length
(`config.max_position_embeddings`), bound by every spec whose config states
one. `resolve_dimensions` rejects an authored `dims:` key that neither the
registry nor the spec's `dim_symbols:` registers. Every primitive's
`flops_fn` / `params_fn` returns a sympy `Expr`, so a primitive's output is
already an algebraic expression rather than a string. The formula printer
(`_DotPrinter` in `ops_base.py`) writes `*` and `^` so a formula copies back
into sympy, and pins operand ordering (`B, s_ctx, s_query, n_verify, s_kv`
first) so a formula never shuffles.

### 2.2 One YAML exit, one walk, then rewrites

YAML is authoring. Structure leaves it once, through `iter_tree`
(`spec_tree/build.py`), as a **`SpecIRTree`**: nodes, edges, roles, zones,
the model spine (embed → layers → norm → head), the stream table, and this
invocation's template I/O on **`BlockMeta`**. Consumers that need structure
read that tree, not `spec.model` / `get_block` a second time.

**`Program`** (`eval/program.py`) is the walk schedule, not a second copy of
the graph. It holds the tree and arranges it into stacks and stages (an op,
or a block template × count). Pairing and this run's dim remaps live here.
**`Binding`** is the value domain — numeric sizes or sympy symbols. Extents
stay global; what one rank holds is the layout's answer.

**`Evaluator`** walks the program under a binding. **LayoutPropagation** is a
Rule on that walk (sharding does not build another graph). The result is an
**`Analysis`**: layers over the program's nodes (cost, shapes, storage,
formats, instances, cache laws). Attribution is a zip/group-by over those
layers, not a second traversal.

The walk's input includes the deployment: the parallel layout, the batch and
context, and the precision profile (`PrecisionProfile`, request field
`precision`). The evaluator resolves the profile against the program into a
`ResolvedPrecision` on `Analysis.precision` — each weight, edge, matmul and
cached tensor takes the most specific rule that selects it, or the precision
the model ships with — and `Analysis.precision_effective()` reports both
values per object. `eval/transforms.py` (`Deployment.analyze`) is the one
place that assembles the walk with the layout rule.

After the walk, serving rewrites a copy of the Program (the analysis is not
re-run):

1. Collective materialization (`materialize_comm_tree`, `layout/`) grafts
   collectives where placement states disagree.
2. `Framework.rewrite` fuses kernels (after comm, because a fused op has no
   formula of its own — cost is the absorbed ops'). Layers rebase off the
   `Rewrite`. Inspector draws the pre-fusion Program; the inference compute
   graph draws the post-fusion Program. Compute-graph L1 is a view over L2
   nodes (`backend/views/abstraction.py`), not another derivation.

Do not re-parse YAML, re-read `dim_values`, or guess from op names to answer
a question the tree or the Analysis already holds.

Model totals preserve heterogeneous structure: a hybrid backbone sums to
`n_mla_layers·MLA_FLOPs + (n_layers - n_mla_layers)·MHA_FLOPs`, not a flattened scalar, so a formula
still shows *which* layer types contribute.

### 2.3 Shape inference is first-class

The walk propagates shape along dataflow edges. `in:` is not a comment — each
node's op receives the already-propagated upstream shapes, and answers through
a **declarative** rule: built-in primitives declare a `shape_kind` — including
`preserve`, `broadcast`, `axis_replace`, `axis_select`, `axis_concat`,
`contract`, `permute`, `source`, and `explicit` (`ShapeKind` in `ops_base.py`).
YAML `custom_ops` may declare the first seven; `source` / `explicit` need a
DimMap in `axis_propagation.py`. Adding a built-in op means declaring its
kind (or a DimMap for an irregular case), never writing a bespoke shape
solver. One
mechanism runs at three scales: inside a component, across nested component
calls, and across model layers. Axes carry identity beside extent, so a
per-rank formula can show which axis the parallelism landed on.

Making shape first-class is what lets the validator run a **geometric
consistency check without executing any numerics** (§4): supported op rules
check rank agreement, matching non-axis dims, and one extent on every axis an
op's signature puts on two of its inputs (the Q/K head width, the key axis of
the probabilities and V, the query rows of a score and of the selection that
says which positions it reads).
Their findings (`shape_mismatches`) are publish-gate errors: a graph whose
tensors do not compose cannot ship merely because its checkpoint bytes add up.
They prove the tensors compose, not that the graph computes what `forward()`
computes.

### 2.4 One walk, two halves

There is no symbolic engine beside a numeric one: the evaluator walks a
program once, with the workload's counts (batch, query and cache lengths,
media counts) as symbols and the model's dims as numbers. Every extent it
emits is a `Dim` with two halves. The identity half is the quantity in the
model's names (`d_model`, `n_heads`, `s_kv`), and it is the formula a tooltip
prints. The law half is the same quantity as a law in the counts, and a point
(`Analysis.at`) reads the number beside the formula from it. The formula and
the number are two readings of one walk, so they cannot drift from each other
or from the rest of the dashboard, and KV bytes fold the same walk.

### 2.5 Bytes are derived, not carried

HBM traffic, KV footprints, weight bytes, and the checkpoint join are
**derived** (weight bytes in one place, `Analysis.tensors()`, which joins
storage, formats and instance counts; `Analysis.iter_checkpoint()` adds the
scale tensors a format implies) — pure functions over the finished analysis — rather than values
carried by the walk. The rule (see the
[deep dive](evaluation_model.md)): the walk computes only what needs the
evaluation frame; everything else derives, because every materialized copy of
a derivable fact is a fork that nothing forces to agree with its source. One
consequence: a kernel fusion's saving needs no arithmetic — the fused node's
traffic is computed from its own boundary, where the eliminated intermediate
simply does not appear.

## 3. Information sources

To make spec generation cheap and accurate, HuggingArch pulls facts from
multiple sources on the HF model — **without ever downloading weights**:

- **`config.json`** — fetched by `fetch_config()` in `backend/hf/metadata.py`,
  trying the custom-model directory → bundled snapshot
  (`backend/arch/snapshots/`) → live HF Hub, the same order `fetch_metadata()`
  uses. This is the source of
  scalar dims (`d_model`, `n_layers`, `n_heads`, `d_ffn`, `n_vocab`, ...).
- **Model skeleton (`print(model)`)** — `_fetch_model_str()` builds an
  empty model on the meta device via `init_empty_weights()`, then calls
  `print(model)` to capture the nested module hierarchy. No weight
  download, no forward execution. Result is cached at
  `~/.cache/huggingarch/model_info/`.
- **Forward source code** — `backend/hf/forward_source.py`
  (`describe_forward_source()`) tries, in order, the snapshot, custom-model
  files, the HF repo's modeling files, local transformers via
  `inspect.getsource()`, and the model-info cache. The available text is fed to the spec-generation agent for
  connectivity review and to a best-effort, non-gating AST diagnostic.
- **Safetensors index** — `backend/hf/metadata.py` (`fetch_metadata()`)
  issues 2–3 HTTP range requests to fetch `model.safetensors.index.json`
  plus per-shard metadata blocks, returning per-tensor name / shape / dtype
  and the aggregate on-disk sizes (`model_storage_bytes`,
  `quantization_metadata_bytes`, `checkpoint_storage_bytes`). No weight bytes
  are downloaded. This is the ground truth for the storage-bytes gate and the
  per-tensor packing / dtype anchor (§4).

For models that are not in the transformers main branch and only published
via `trust_remote_code` in their model card (Kimi, MiMo, GLM-MoE, etc.),
HuggingArch fetches `modeling_*.py` / `configuration_*.py` from the model
repo and feeds the forward source to the agent as text — never importing
`flash_attn` and friends, so the analyzer doesn't need a CUDA environment to
read those models.

### Example: model skeleton

```
DeepseekV2ForCausalLM(
  (model): DeepseekV2Model(
    (embed_tokens): Embedding(102400, 2048)
    (layers): ModuleList(
      (0): DeepseekV2DecoderLayer(
        (self_attn): DeepseekV2Attention(...)
        (mlp): DeepseekV2MLP(...)              # dense
      )
      (1-26): 26 x DeepseekV2DecoderLayer(
        (self_attn): DeepseekV2Attention(...)
        (mlp): DeepseekV2Moe(...)              # MoE
      )
    )
  )
)
```

`print(model)` shows what modules exist; the **forward** sources show how
they connect (block pattern, residual placement, MoE routing logic, the
selection logic for heterogeneous layers).

---

## 4. Validation: gates and diagnostics

Letting an agent write YAML isn't enough — LLMs routinely produce
"plausible-looking but wrong-by-counts" specs. Validation lives in the
package `backend/arch/validate/`, composed by `_orchestrator.py`; the
publication entry point adds the analysis replay (CLI:
`python -m backend.inference.validate <model_id>`). It returns a result dict
whose `errors[]` list is the publish gate: `valid = len(errors) == 0`.
Checkpoint-backed errors use external data. The axiom subsystem analyses the
whole model once and, at every component call, judges the component's claims
(from `claims/components/`) against the cache that call grows and checks that
an SWA-family call keeps a capped cached tensor; when the model calls an
attention-kind component that persists a cache (`roles.kind_of(role) ==
"attention"`), it also checks active `config.sliding_window` against the
presence of a bounded KV stream.
Everything not on the gate list is a
**non-gating diagnostic** — fed back into the agent's refinement loop, but
not itself a reason to block a spec from shipping.

> This section summarizes the validation layer. For the full treatment — the
> deterministic-anchor principle, the byte anchor's blind spot and how axioms
> cover it, and the guard-ablation evidence and its current-tree caveat — see the
> [Validation deep dive](validation.md).

Validation returns early with `No spec matched for ...` — a resolution
prerequisite, not a guard result; a config or checkpoint that cannot be fetched
raises (infrastructure, not an error for the spec writer). Once a config and spec resolve, the gate (`_gating_errors` in
`_orchestrator.py`) collects errors under eight levers — the same levers the
guard-ablation study switches off one at a time:

| Lever | Ground truth | Gates on | Modules |
|---|---|---|---|
| `weight` | safetensors header: names, shapes, dtypes, bytes | an HF tensor no spec leaf claims, or a spec-stored name the header lacks; per-tensor element mismatch; weights + declared buffers ≠ `model_storage_bytes`; the spec's checkpoint total ≠ the shard headers' own byte spans; the per-rank weight ledger and tied copies | `_matching`, `_checkpoint_names`, `_weight_ledger`, `_tied_copy`, `eval/checkpoint` |
| `packing` | header per-tensor shape + dtype; `quant_context` | stored element count and dtype that each contradict the scheme (a compensating packing error the byte sum cannot see); a quant override that selects no tensor; a role holding two stored precisions in one stack; prefill and decode forms disagreeing on a tensor's format; an unknown `quant_method` not described by `quant_context` | `_packing_consistency` |
| `shape` | the spec's dims and op rules | tensors that do not compose (§2.3), and per-op DimMap inconsistencies | `_shapes`, `axis_propagation` |
| `analysis` | the walk itself | an op the walk reaches with no layout rule, or a per-rank join that does not build | `_analysable` |
| `schedule` | `config.json` per-layer lists and named param values | a per-layer schedule that leaves a listed value unhandled; a config-named param not bound to its op | `_schedule_exhaustiveness`, `_activation` |
| `structural` | config rope sections; declared masks; the stored weights | a text rotation that contradicts `mrope_section` / `xdrope_section`; a mask declaration that is inconsistent; a parameter that is stored but never read | `_rotary_positions`, `_attention_masks`, `_unread_parameters` |
| `axiom` (+ `swa_window`) | component claims; `config.sliding_window`; cache declarations | a KV-growth claim the analysis contradicts (also in each `decode_variant`); DSA ops or `kda_layers` with no `attn_variant`; an SWA-family cache that grows without a cap; a windowed config modeled entirely as dense attention; inconsistent KV / attention type contracts; a selection read whose cache declares no bounded read law | `_axioms`, `_type_contracts`, `_selection_reads` |
| `source` | forward source | a cross-layer stream whose `src` anchor is absent from the source, or that has no producer or no reader | `_cross_layer_channels` |

The publication entry point (`backend/inference/validate.py`) adds an analysis
replay to these. Everything else validation computes is a non-gating
diagnostic fed back to the agent: the forward-source AST diff (call order,
residual count), module execution at small configs, the FFN activation versus
`hidden_act`, parameter counts versus the model card, reuse between drafts,
and whether forward source was available at all.

The rest of this section covers the schema-load checks that run before the
gate and the checkpoint join.

### 4.1 Schema-load hard checks

In `backend/arch/document.py`, `backend/arch/loader.py`, and
`backend/arch/schema/`. The
document is parsed first, and rejects what only an author can get wrong:

- **A key the document schema does not name is an error naming the key.**
  `extra="forbid"` on every model, so `dim:` for `dims:` fails at the file
  rather than loading a spec with no dimension bindings, and a selector
  spelled `strides:` fails rather than matching every layer.
- **Every `per_layer.assign` type must have a `map` entry that binds it.**
  A generator with nothing to build from selects layers and produces
  nothing.

Lowering then runs, and the `ArchSpec` root validator `raise ValueError` for:

- **`template:` references must resolve to an existing block template.**
  "Existing" means any of: components from the library / adapters tiers;
  drafts activated by this spec's top-level `drafts:` field; or inline blocks
  in this spec's `blocks:` section. Only errors when none resolves.
- **`inputs:` references must name an earlier entry in the same `model:`
  list.** The validator walks the model layer list top-down, accumulates
  seen `name`s into a set, and on every `inputs:` entry checks set
  membership. This rejects forward-jumping references, self-references, and
  any A↔B mutual reference — so model-level dataflow is a forward DAG.
- **Further rejects:** duplicate `inputs:` entries; a `tied_weight.to` that does
  not name an earlier layer; conflicting quant-override selectors; quant
  sibling tensor names (`*_scale`, `qweight`, …) anywhere in component or
  inline-block YAML; and role names `roles.yaml` does not classify.

An important property: **the validator does not use a topology whitelist.** When
the agent encounters a structure the library can't express, it defines the
new component (as a draft it activates, or inline in the spec) and the
reference can resolve in the loader's local namespace. This layer hard-rejects
bad references and unsupported schema constructs, but novelty by itself is not
an error.

### 4.2 Storage bytes and the per-tensor join

The unit of comparison is **storage bytes**, not element count. The spec side
is produced by `Analysis.iter_checkpoint()`: the walk's storage/formats join,
plus format-implied scale siblings, each carrying on-disk dtype, packing, and
byte count. `_orchestrator.py` sums those
bytes and compares against the safetensors header aggregate; a non-zero
`model_storage_bytes.diff` appends an error. Element count (`Σ numel`) is retained only as
a secondary diagnostic — reliable for single-precision checkpoints, but not
gating, because bytes are **the only unit that needs no conversion** in a
mixed-precision checkpoint (FP4 routed experts + FP8 attention + BF16 norms
in one file).

The per-tensor join comes first and gates on its own: an HF tensor pattern no
spec leaf claims (`unmatched_hf_tensors`) or a pattern whose physical element
count disagrees with its leaf (`param_mismatches`) is an error. The byte total
is a checksum on that join — it catches a wrong width but not a swapped
submodule with the same total. The reverse direction — a name the spec stores
that the header lacks — gates too (`_checkpoint_names`).

The gate rests on the fact that **every safetensors tensor name carries
structured information** — both topology and quantization packing — which the
matcher (`backend/arch/validate/_matching.py`) parses.

#### What tensor names tell us about topology

HuggingFace models follow a fairly stable naming convention:

- `model.layers.X.self_attn.q_proj.weight` — attention Q projection in some
  layer; `.layers.X.` is the block-internal boundary, prefix is model-level
  path, suffix is the block-internal module path.
- `model.layers.X.mlp.experts.X.gate_proj.weight` — a single expert in an
  MoE expert bank; `.experts.X.` denotes one of N homogeneous experts.
- `model.vision_tower.encoder.blocks.X.attn.q_proj.weight` — vision tower
  uses `.blocks.X.` instead of `.layers.X.`.
- `model.language_model.layers.X.self_attn.q_proj.weight` — multimodal
  nested stack (Gemma 4, Kimi K2.5), with an extra `language_model.`
  prefix.

The spec declares each of those parts — the model's `checkpoint.root`
(`model`, `language_model`, or none), each stack's address (its name under the
root, or `checkpoint.prefix`), and where an index sits (a stack's own,
`weight_copies.checkpoint: unrolled` for an expert bank, `checkpoint.index:
local` on a repeated node) — and `spec_tree.compose_module` composes every
stored tensor's full name from them, so the spec names the four tensors above
exactly as the checkpoint does.

#### What tensor names tell us about quantization

Each quant scheme is a YAML under `backend/arch/quant_schemes/` (awq,
compressed-tensors, fp4, fp8, fp8_ue8m0, gptq, modelopt, mxfp4,
mxfp4-pack-quantized, nvfp4), parsed by the
dataclasses in `backend/arch/quant_schemes/__init__.py` (§5). A scheme declares its
packed-weight storage suffix (GPTQ/AWQ `qweight`, MXFP4 `_blocks`, FP8 the
bare `.weight` at fp8 dtype) and its metadata siblings (`scales` / `qzeros` /
`scale_inv` / …), which are accounted separately and do not count as logical
  weight.

In other words: the quantization layout is reflected in tensor names and
dtypes. Seeing `qweight` indicates GPTQ/AWQ-style packing (the bit width comes
from the resolved scheme/config);
seeing a `_scales` sibling at UE8M0 means MXFP4 per-block exponents.
HuggingArch doesn't guess: when a spec is generated, the agent translates
`config.quantization_config` once into the spec's structured `quant_context`
(per role, overrides, default dtype); from then on the scheme comes from
`quant_context`, and the rest is name- and dtype-driven self-identification.

#### Matching procedure

1. **Name both sides in full.** Every stored tensor
   (`Analysis.iter_checkpoint()`) carries the name composed from the spec's
   declared addresses; the header carries the snapshot's normalized names.
2. **Join by exact equality** (`CheckpointJoin`). Nothing is stripped or
   folded, so a vision tower's `q_proj` cannot stand in for the text
   backbone's, and an MTP layer cannot hide behind its backbone namesake.
3. **Aggregate, don't pair 1:1.** In a heterogeneous stack, the same
   module path can be claimed by multiple spec nodes (e.g.
   `input_layernorm` exists in both dense and MoE templates); the matcher sums
   every matching spec node and compares the total against the HF group.
4. **Unmatched tensors.** HF-side tensors with no spec claimant land on an
   unmatched list — usually a sign that the spec missed a module (forgot
   the router gate, expert bias, etc.).

#### The publish gate

Final criterion: `validate()` returns `valid: true`, equivalently an empty
`errors` list. Within the checkpoint gate, spec-derived storage bytes must equal
the safetensors byte total and the gated unmatched-HF list must be empty. Gate
errors and the available per-node logical-parameter diagnostics are written
back to the agent for the next refinement round. The aggregate storage error
itself does not claim a per-module byte localization.

This layer also indirectly catches shape errors: if a `linear`'s
`out_features` is misdeclared, its param count immediately diverges, the
diff localizes it to a specific module, and the agent's feedback reads
"`self_attn.o_proj` claimed X params, actual is 1.5X" — more direct than
any graph-level shape solver could give.

Graph-level `shape_mismatches` gate as well, under the `shape` lever — see §2.3.

---

## 5. Quantization

Quantization is a sweet spot for the spec system because HuggingArch
**decouples parameter structure from weight storage format** by design.

> This section summarizes quantization. For the full model — per-role quant
> context, schemes as data, per-tensor materialization, and why mixed precision
> makes bytes the validation unit — see the [Quantization deep dive](quantization.md).

**Architecture (params / FLOPs) is dtype-agnostic.** The `linear` op in a
spec cares how many parameters exist and how many FLOPs it produces, not
whether they live as BF16, FP8, or INT4. The model structure doesn't
change with the quantization scheme.

**Storage and bandwidth (memory traffic) is dtype-aware.**
`eval.formats` applies tensor overrides, per-role schemes, and defaults
during the walk. Packed data bytes and metadata siblings come off
`Analysis.iter_checkpoint()`; `backend/inference/weight_breakdown.py`
aggregates that join rather than maintaining an independent overhead formula.

**Quant schemes** live as YAMLs under `backend/arch/quant_schemes/`
(awq, compressed-tensors, fp4, fp8, fp8_ue8m0, gptq, modelopt, mxfp4,
mxfp4-pack-quantized, nvfp4). Each declares
storage suffixes and dtype, packing factors, metadata siblings (scale / zero /
etc.), and bit-width resolution — no Python. The spec's `quant_context` names
the scheme per role; the serving path never re-reads `config.quantization_config`.

This decoupling lets one spec model different deployment precisions. The one
entry point is the **precision profile** (`backend/arch/precision_profile.py`,
request field `precision`): rules `selector → format` in four tables —
weights, activations (the edges between kernels), matmul, and cache —
selected by declared vocabulary (roles, stacks, cache slot kinds), never by
node or tensor names. The evaluator resolves it into `ResolvedPrecision`
(`backend/arch/eval/precision.py`): each object takes the most specific rule
that selects it, or what the model ships with, and
`Analysis.precision_effective()` reports shipped and effective side by side
(`/precision/effective`). So the same spec can simulate FP8 deployment from a
BF16 checkpoint, or answer "with NVFP4 weights and an FP8 KV cache, how big a
model fits on one card?" — a different binding of the same walk, with the
spec untouched.

---

## 6. Agentic spec-generation pipeline

The original goal: "input an HF model id, output a verified spec." This is
an agentic pipeline implemented by the `backend/spec_worker/` package.

### 6.1 Vast majority: compose existing components

Most newly released models are familiar topologies — hybrid GQA + MLA,
SwiGLU FFN + 256-expert MoE, sliding window, a different RoPE. The
component library already has a wide selection (and grows with each new
model). New models only need to fill the attention / ffn / norm slots in
the model spec with existing component names. The adapter layer
(`components/adapters/`) is a thinner shim: it handles tensor-name
differences between same-topology checkpoints (e.g. `wq` vs `q_proj`)
without polluting the library baseline.

### 6.2 Prompt construction

`backend/spec_worker/_prompts/system.py::build_system_prompt()` assembles the
system prompt. Its helpers in `_prompts/components.py` expand it with:

- **Op registry table** — every primitive op's name + formula signature.
- **Component manifest** — each library + adapter component's name, role,
  and one-line description. Note: the full YAML graphs are NOT inlined;
  the agent reads any component file on demand to avoid context blowup.
- **Schema docs + curated examples** — a few verified specs for the agent
  to learn from.
- **Ground truth** — this model's forward source, `config.json`, and
  safetensors tensor list.

### 6.3 Prompt architecture diagram

```
┌──────────────────────────────────────────────────┐
│  System Context (auto-expanding)                 │
│  ├── Primitive Ops table   ← OP_REGISTRY         │
│  ├── Component Library     ← components/*.yaml   │
│  ├── Schema docs           ← static              │
│  └── Reference examples    ← curated models      │
├──────────────────────────────────────────────────┤
│  Ground Truth 1: Model Architecture              │
│  └── print(model) from transformers              │
│      via init_empty_weights (no weights needed)  │
├──────────────────────────────────────────────────┤
│  Source Input 2: Forward Logic                   │
│  └── describe_forward_source() strategies        │
│      available DecoderLayer / Attention / MLP    │
├──────────────────────────────────────────────────┤
│  Ground Truth 3: Weight Tensors                  │
│  └── safetensors index.json + shard headers      │
│      per-pattern shape, dtype, count             │
├──────────────────────────────────────────────────┤
│  Task + Instructions + Rules                     │
└──────────────────────────────────────────────────┘
```

The coding agent writes YAML and invokes
`python -m backend.inference.validate`; it may read the YAML component library
listed by the manifest, but the prompt forbids reading implementation Python.

### 6.4 Agent backends

Abstracted in `backend/agents/base.py`. Currently implemented: `claude.py`,
`codex.py`, `kimi.py` (CLI subprocess wrappers). `spec_worker.runtime` acquires
a per-model lock and the worker spawns the agent as a subprocess. The agent
writes YAML into a per-run overlay (`spec_worker/overlay.py`), never the
shared tree, calls the validator, and uses errors plus diagnostics to refine
the spec. When the agent stops, the worker runs `validate()` once more in a
fresh subprocess; a non-empty `errors` list sends the agent back for a repair
round (bounded by `spec_worker/limits.py`), and only an empty one is
published. A run that fails on one backend can fail over to the next
(`spec_worker/failover.py`), and a stopped run resumes from its draft
(`spec_worker/resume.py`).

### 6.5 Pipeline flow

```
Trigger: spec-generation or refinement request (starts a background job)
         │
         ▼
   ┌─ build prompt ────────────────────────────┐
   │  1. build_system_prompt()                  │
   │     - primitive ops table          ← auto  │
   │     - component manifest           ← auto  │
   │     - formal bases (`base:` stems) ← auto  │
   │     - schema doc                   ← static│
   │     - example specs                ← curated│
   │  2. get_ground_truth(model_id)             │
   │     - model skeleton + forward source      │
   │     - safetensors tensor patterns          │
   └───────────────────────────────────────────┘
         │
         ▼
   subprocess: the configured coding-agent CLI
         │
         ▼
   coding agent, in its per-run overlay:
     1. Write YAML under the overlay's models/
     2. python -m backend.inference.validate <model_id>
     3. Read errors and diagnostics → fix YAML → goto 2
         │
         ▼
   worker re-validates (fresh subprocess)
     errors → repair round · no errors → publish
         │
         ▼
   frontend polls the job status (/api/spec/status)
```

### 6.6 Auto-expansion guarantees

| Prompt section          | Source                       | Auto-expands when…           |
|-------------------------|------------------------------|------------------------------|
| Primitive ops table     | `OP_REGISTRY` at runtime     | New `register_op()` call     |
| Component library       | Scans `components/library/`, `adapters/` and `drafts/` | New YAML file added |
| Reference examples      | Hardcoded filenames          | Manual update (curated)      |
| Model architecture      | `_metadata.get_model_info()` subprocess | Automatic per model          |
| Forward methods         | `describe_forward_source()`  | Best-effort per model        |
| Tensor patterns         | `spec_worker/_metadata.py::get_tensor_section` | Automatic per model |
| Validation result       | `inference.validate.validate()` | Automatic per model  |

### 6.7 The tail case: genuinely new topology

When a model introduces a truly novel topology (DSA's sparse attention
indexer, KDA's kernel decomposition, etc.) that the existing library can't
express, the agent is steered toward adding a new component YAML under
`components/drafts/`, listing its stem in top-level `drafts:`, and referencing
it locally. Inline `blocks:` cover model-specific block graphs. New components
go through the same loader and validator checks — so
**extending the system uses the same machinery as using it**. This is what
keeps HuggingArch from becoming a "supports N whitelisted architectures"
tool as the model landscape keeps moving.

### 6.8 After publish: review, evidence check, Agent Fix, repair, PR

Validation answers "does the spec agree with the checkpoint"; it cannot
answer "does the spec compute what the source computes". Four agentic steps
follow a published spec:

- **Semantic review** (`spec_worker/reviewer.py`) — a reviewing agent reads the
  spec, the staged forward source, `config.json` and the tensor list, and
  writes a step-by-step table of forward ↔ spec node ↔ verdict, a defect
  list, and PASS / NO_PASS. A failing validate forces NO_PASS.
- **Evidence check** (`spec_worker/review_evidence.py`) — each claim the review
  makes is checked against the run's snapshot and marked verified,
  unverified or contradicted, so a hallucinated finding does not become a
  work order.
- **Agent Fix** (`spec_worker/fixer.py`) — a fixing agent repairs the record's
  **work order** (`spec_worker/work_order.py`) and nothing else: it never
  free-runs over a spec nobody complained about, and an empty work order is
  refused at every layer that could still build a prompt from it. The work
  order has one declaration and five producers, declared together
  (`Producers`, whose fields have no defaults, so a caller cannot quietly
  resolve a shorter one). Each origin carries the **framing** the prompt owes
  it: a `REFUSAL` is our own deterministic check rejecting the spec (a
  repairable load rejection, a re-check's validate errors) and every one is
  to be resolved; `AUDITED` is a NO_PASS review, whose findings are checked
  one by one against the run's snapshot first; a `CLAIM` is someone's
  words — the unresolved change requests on the spec's pull request, and the
  author's own instruction — quoted between markers minted for that run and
  weighed against `config.json`, the checkpoint and the staged source, with
  anything they contradict reported back instead of applied. (What *bounds*
  the edits is not the prompt but the writable overlay: the record's own
  identity YAML and its drafts.) Who may produce a PR item is GitHub's own
  fact and is decided where that fact lives
  (`service/github.pr_change_requests`): an author GitHub reports as having
  write access to the repository, never a bot, and never a login a user
  typed into their own profile. An author whose access GitHub will not
  report is neither — their comment is not ordered and not ruled out, so
  the producer reports it as unread (below).

  A fix run also says, for each item it was given, whether it **applied** it
  or **declined** it and why (`work_order.Answers`, read from the run's own
  words against the order the prompt showed, each item carrying a tag of its
  own). That used to be prose in a log, so "I set rope_theta to 500000" and
  "I left this alone, config.json says otherwise" both read as a successful
  run — and a loop could not tell them apart.
- **Repair** (`spec_worker/campaign.py`) — a repair is a campaign, not a
  run: fix what the work order names, re-verify with a review, and go again
  while that is still making progress. The rule "a fix is not done until a
  review says so" used to live in the browser, which chained a review after
  every fix; it lived only while the tab stayed open, nothing bounded it,
  and nothing could say afterwards what the rounds achieved. The loop is now
  one job (`RecordJob.REPAIR`) and one module; the rest of this section is
  that loop.

#### A repair campaign, and the three questions about how it ended

A campaign knows exactly how it can end (`campaign.Stop`) — one member per
outcome a person would do something different about:

| stop | when | what the person does next |
|---|---|---|
| `verified` | nothing names a defect, and the review after the last fix passed | open the pull request |
| `no_pass` | everything named was repaired or answered, and the spec's own latest review still says NO_PASS | read that review's findings; the publish gate reads NO_PASS too |
| `unverified` | a review could not reach a verdict | run a review |
| `unread` | nothing readable names a defect, and something could not be read | the message says what; try again once it can be read |
| `nothing_named` | nothing named a defect to begin with | run a review, or say what to change |
| `no_progress` | the last fix left the stored spec exactly as it was | read what it answered; asking again changes nothing |
| `rounds` | the campaign used all the rounds it is allowed | start it again — but read why it is not converging |
| `allowance` | this hour's agent runs are used up | come back within the hour |
| `taken` | another run of this record already held the key one of the campaign's runs needed | start it again once that run has finished |
| `busy` | the server had no room to start one of the campaign's runs | start it again shortly |
| `stopped` | the campaign no longer holds the record (asked before each run, where that run's key is taken, and again between a round's fix and its review — a stop in any of those gaps kills no agent, because none is running yet) | start it again |
| `withdrawn` | the record stopped being one a repair can run on | the cause is in the message |
| `failed` | a run failed | the run's own message says what |

Three questions get asked about an ending and they are three different
things: did the campaign BREAK (`Stop.broke` — only `failed` does), did it
REPAIR the spec (`Campaign.repaired` — a review passed what it left behind,
and nobody is waiting on an answer it gave), and is somebody STILL WAITING
for a reply (`Campaign.waiting`). The job's own `success` therefore has
three values and not two: true when the spec was repaired, false when the
campaign broke, and neither when it did neither — a campaign that answered
a reviewer rather than changing the spec did its work and has something for
the person to read, so the page shows it in a third colour instead of
flashing "the repair failed" over it. Reading "repaired" as the run's
success painted every ending but one red.

That somebody is still waiting is a fact about the campaign rather than
about how it ended, because it can be true of ANY ending: a campaign that
declined a reviewer's comment and then ran out of rounds leaves the same
person waiting as one that declined it and passed its review. Written into
the endings instead, it made them a grid — the verdict × whether a request
was answered — and only one cell of that grid said it out loud. It is now
one sentence the campaign adds to whichever ending this is
(`Campaign.message`, the one place the stop's sentence, the specific cause
and that sentence are joined).

The two budgets are two stops because the person does something different
about them, and because they are counted by different things. The rounds
are the campaign's own bound. The hour's runs are the actor's allowance,
and the unit is ONE AGENT RUN. Every agent run this deployment serves starts
in one place — `spec_worker.run_claim`, which takes that run's key, asks
whether anyone still wants it, and spends one run of the allowance with it —
so a run that never started costs nothing: not one the server had no room
for, not one whose key another tab held, not one the launcher refused, and
not the rounds the loop decides not to run. One rule for every way of
starting a run: the ones keyed by RECORD (a review, a fix, a re-check, an
admission, a pull request, a campaign, and each run a campaign's rounds
start) and the ones keyed by MODEL (a generate, a refine, a describe). A
claimed run is handed on in one of two ways, and the claim is what it is
handed to, so each way pairs the undo once: to a job thread
(`Claim.launch`) or to the caller's own generator (`Claim.run_here`, which
is how a campaign's rounds run — under the campaign's job rather than jobs
of their own). The second exists because the first does not cover it, and
what it draws the line at is the run's FIRST STEP: everything before that
— beginning the round's durability row, binding it — is the claim's to
undo, and everything after it belongs to the run, which releases its own
key. Owed back by nobody, a round that died there held the record's key
for the campaign's whole lease. (The one agent run outside all of this is
the CLI's own, `custom_model.py`: nothing counts a local operator's runs.)
The
routes hand the allowance down as a capability instead of charging above
the launcher and remembering to refund each of its refusals
(`routes/spec._allowance` — spend one run, answering in this deployment's
own words, and give one back). An hour's
allowance that is quietly shorter than it says is invisible: the next
click is simply refused sooner. The one case where a spend still has to be
given back is a launch that raises after the key is held, and that is one
undo of both halves at once (`run_claim.Claim.give_back`). What `start_job`
itself wrote before raising is `start_job`'s to take back
(`runtime._forget_job`): a launcher reaching into the job tables would be
keeping its own copy of another module's bookkeeping, and a row left
saying "running" is read as a run that is still going.

The model-keyed endpoints answer in an older envelope, and that is all
their own adapter adds (`api._spec_preflight.claim`: `success: False`, and
`duplicate` for what the record endpoints call `already_running`). So "take
the key, make sure the run is still wanted, pay for it, and undo both if it
does not start" has one implementation and not one per key shape — the two
agreed for a while and then stopped, the model-keyed one charging above its
launcher and having to remember a refund on every way of being refused.

Two sentences this layer cannot write are the caller's: another run of
this same key is already in flight, and the server has no room for any.
They are different things to do something about, and one sentence standing
for both told a person whose own fix was still running that the server was
busy. Every answer the claim itself gives — refusals included — names the
run it is about (`kind`, carried on the claim and said once, where the run
is claimed), because the caller has to poll whatever is going, and a
refusal without it left the page unable to name the run it had just been
told about. (The model-keyed envelope has no field for it, and that caller
does not need one: it clicked generate, and what it polls is that model's
own key. A record takes several kinds of run, and which of them a repair
means is the backend's answer, so a record's page has to be told.)

The sentence for an allowance that is used up belongs to the one
thing that counts (`routes/spec._no_runs_left`): where runs are counted at
all, one counter counts generate, refine, describe, review, fix and every
run a campaign starts, so the sentence names the allowance and not the
action — "Review limit reached" was a limit that does not exist. Where they
are not counted (an admin, a self-hosted deployment) the claim is handed no
allowance, and that is something the caller has to say out loud:
`run_claim.take_claim` gives `allowance` no default, because a forgotten
one would be a silently free agent run that nothing downstream could tell
from a paid one.

The cause, where there is one, is the campaign's to report
(`Campaign.reason`): the refusal a round read off the record, the producer
that could not be read, what the failing run said. It LEADS the sentence a
person is shown, because it is the specific half, and the stop's own
sentence — the same one for every campaign that ends that way — follows it
(`Campaign.message`, the only place the two are joined). `Stop.message`
alone would tell someone "it was deleted, it is waiting on a re-check, or a
library spec replaced it" when the round already knew which. And three
endings have no sentence of their own at all: a run that could not start
was refused in the words of whoever refused it — the counter's own "out of
runs this hour", "another fix of this record is already going", "the server
had no room to run the review" — so all `taken`, `busy` and `allowance` add
is what the person does next. Said in both places it was said twice, and
the generic half was the vaguer of the two ("this repair's next run", where
the refusal knew it was the fix).

Five endings mean "nothing names a defect any more", and they are five
words rather than one because the person's next step differs in each
(`_nothing_left`, asked at the top of every round): something could not be
read (`unread`), nothing named a defect to begin with (`nothing_named`), or
else the last review's verdict — a PASS (`verified`), a standing NO_PASS
(`no_pass`), or no verdict at all (`unverified`). They are asked in that
order, strongest fact first: an unread producer before anything, because an
order that is empty because GitHub was down says nothing about the spec;
then the verdict, because a review that reached none stops the campaign
rather than letting the next round repair on top of text nobody checked.
(So "store the rounds and these can collapse back into one stop plus the
verdict" is wrong, and was once written here — with the verdict alone, a
PASS over a request that was answered rather than changed reads as
repaired. That is exactly why "somebody is still waiting" is a second
question about the campaign and not a sixth ending here.)

`unread` is the answer that must never come out green. A producer can say
three things, not two: nothing, these items, or "I could not be read"
(`work_order.Read` — items plus what could not be read, carried on the
order as `WorkOrder.unread`). The two producers that leave this process
answer in that shape: the pull request and the record's own reviews.
GitHub returning 502 — or this deployment having no GitHub credentials, or
GitHub not saying whether a commenter may ask for changes, or a pull
request having more comments than one prompt takes (each of that read's
windows is bounded, and each says when it hid something), or the reviews
table being unreachable (`spec_generation_reviews.ReviewsUnavailable`,
raised rather than answered with an empty list — by every reader of that
table, including the one the publish gate asks whether a newer review has
overturned a PASS) — is not the reviewers being happy, and an order that
is empty for that reason says nothing about the spec.

The record itself has the same three answers between rounds: as stored,
gone, or unreadable (`_record_standing` — "the database did not answer" is
not "your record no longer exists"). And whether the saved bundle opens at
all is one reader every agent run on a record asks before it takes a key
or spends a run (`record_jobs.why_unopenable`): a refusal no agent can repair
(`bundle.RefusedRecord` — retired syntax, say) leaves nothing to work on,
so Review, Agent Fix and a campaign all answer with it instead of
"nothing names a defect in this spec" on one button and, on the other,
spending a run to come back with the same sentence from inside it.

So an order that is short because something could not be read shows on
the page as unread rather than as a clean spec, the launcher refuses with
it, and a campaign stops on it instead of reporting a record with an
unresolved change request as repaired. (A merged or closed pull request is
the one case that really names nothing: there is nowhere left to push a
repair.)

The same principle one layer out: a fact that is unknown is carried by the
thing it is about. A verdict that could not be read is said on its own row
(`latest_verdict_unread` on a record, `verdict_unread` on a review run) —
two readers, each able to fail alone. One sentence beside the list had to
be joined back to its subject by whoever drew the badges, and that join
smeared one reader's outage over every row of both. The account page holds
one work-order read per record the same way, all of it or none
(`repairButton.workOrderRead`): half of an answered read beside half of a
failed one is how a stale "nothing names a defect in this spec" kept the
Agent Fix button disabled after a re-read failed.

What keeps it from spinning is the fix's answers: a DECLINED **claim** is
settled even though its producer still names it — a reviewer's comment stays unresolved on
GitHub until a human resolves it — and the reason is what the human is
shown instead of another round. Only a claim: a load refusal, a re-check
error or a review's finding is named by a check that will stop naming it
once it is actually fixed, so the fix agent's own word must not retire
one. That is also exactly the set of answers that leave somebody waiting
(`work_order.Answers.declined_claims`, one rule read two ways), which is
why a campaign whose review PASSed but that answered one of them is not
`repaired`: a PASS says the spec as it stands is right, it does not say the
reviewer was answered. A declined FINDING is nobody's
request — when the check stops naming it the defect really is gone, and
there is nobody to reply to. Each round re-reads the record, so round
two repairs what round one stored and the review judges what the fix
wrote. Which records take which repair at all is one answer
(`routes/spec.repair_offer_for`: core's status rule
`record_jobs.repair_offer` plus the one fact only the service layer knows,
that a library spec may have replaced the record): a live record takes a campaign, a pending
one takes a single fix run gated by a re-check — its fix is promoted onto
the working candidate, which may be another record, so it is not one
record's campaign — and an engine-blocked one takes neither. The account
page labels and routes its button from that answer and never reads the
status itself.

Progress is the stored spec changing, and nothing else — which is also
what an APPLIED answer is checked against: "applied" is a claim about an
edit, so a run that reports it and leaves the spec byte-identical settles
nothing (a DECLINED answer settles either way, because not editing is
exactly what it says it did). The evidence is the round's, not the item's:
nothing says which item an edit belongs to, so a round that edited for one
claim and merely claimed another settles both — the backstop is that the
claim's producer keeps naming it, so the next campaign orders it again. A
reviewer's comment stays unresolved on GitHub and a re-check keeps
failing, so that holds for every producer that lives outside the request
— except the owner's own note, which lives only in the request that
carried it. It is therefore lost in two ways, not one: a round that
settles it wrongly retires it, and so does the campaign simply ending
before it was settled (used-up rounds, used-up allowance, a busy server, a
stop) — and the stop for each of those says "start it again", which would
start it without the note. So the box is emptied on the answer and not on
the attempt — and on the answer to THIS note: nothing stores notes, so an
answer says a note was answered and not which one, and what the page knows
instead is the text it sent and the text still in the box
(`repairButton.noteWasSpent`, read off the `answers` a fix run and a
campaign's rounds both report). Those two are the note's identity, so a
repair that was already running (which this click sent nothing to) empties
nothing, and neither does an answer to the note a person has since typed
over. Two costs stay, and the box errs the same way in both — toward
keeping what was typed. The first is the way above that this does not
cover: a round that settles the note WRONGLY retires it, and nothing
outside the request remembers it. The second is the reload: a page that
comes back and picks the running repair up again never sent it a note, so
it has none to spend and the box keeps what is in it — which the person may
then send a second time. Storing notes as a
producer is the thorough fix for both, and it is the same schema the rounds
want below.
The same cost covers a miswritten answer: the verb is read, the reason
after it is not (`work_order._ANSWER_LINE` — "applied, nothing was
changed" is an APPLIED with a confusing reason, because telling that from
a real reason means reading English), so what catches it is the evidence
above and the producer, not the pattern. An answer that settles its item removes it
from the next order, and the campaign then ends at the top of the loop
with nothing named.

The account page decides nothing about any of this. It reads which repair
a record takes (`repair`), what the fix would work from (`items`,
`unread`), and — when the order names nothing — the refusal `/fix` itself
would answer (`nothing_to_repair`), which is also what says whether the
owner's own note is the one thing that would change it. The rule for the
button is one exported function with its own tests
(`web/src/repairButton.ts`): the page used to work out "nothing names a
defect" from the counts, in its own wording, and the rule for a failed
read lived in a ternary where nothing could test it — which is how a
failed read left the button disabled for ever.

A round's two runs each keep their own transcript and their own durability
row (`runtime.nested_run_row`): under one job they would both write onto
the campaign's row and the review's log would replace the fix's. For the
same reason a PASS hands on the record the review actually judged — an
admission measured against the text the campaign started from would
describe a spec that no longer exists, and then sit on the review row of
the one that does. Those rows follow the same rule a job's own row does: a
restart that kills a round says `interrupted` on its row, and what the
round writes as it unwinds does not replace that with "done, reported
nothing" (`runtime.interrupted_already` — one state both kinds of run
write, since a round has no job dict of its own to read it off).

**Two more costs, stated rather than fixed.** A pull request contributes
at most twenty change requests to one order, oldest first, and that cap is
applied where the comments are read — before the answers of earlier rounds
are subtracted. So twenty comments a fix DECLINED keep their places (a
reviewer does not resolve a comment because an agent disagreed with it),
and the twenty-first waits for a human to resolve something on GitHub. It
never reads as a clean spec: the order says so under `unread`, in those
words. And a campaign is not the only writer of a record — a generate or
refine of the same model runs under its own key, and whoever writes last
wins (`records.update_spec`). The record's key only stops a second repair.
A campaign that was overwritten mid-flight reviews what is stored, which
is the right thing to review, but its rounds then describe edits that are
gone; fixing it means a record write that fails when the text changed
underneath, which is a change to every writer, not to the loop.

**Not persisted (decided, not overlooked):** the rounds themselves — what
each ordered, what it answered, the verdict — live in the job's in-memory
events. After a restart a finished campaign still reports its verdict and
message from its durability row (which is what the page colours itself
from), and each run's transcript is still on its own row, but the
round-by-round summary is gone. Keeping it means a schema for rounds and
answers, and the thing worth keeping is an answer about an item
(`WO-xxxxxx: declined — config.json says 64`), which is only meaningful
next to the item that produced it; a record's answers are worth storing
when they start feeding the NEXT campaign rather than only the page. That
is the next wave, and until then the cost is stated here.

#### Opening the pull request

After a PASS, the author can open a pull request: an admission dry run, then
a spec-bundle PR opened by a GitHub App (`backend/service/spec_pr.py`).
Opening it does not end the loop — a reviewer asking for a change on that PR
is a work order, so the same Agent Fix repairs the record and the author
pushes the result to the open PR. An agent that needs an op the registry
lacks is chained to an op writer and reviewer (`spec_worker/_op_chain.py`,
`backend/op_workers/`).

### 6.9 Key files

| File                                       | Role                                                        |
|--------------------------------------------|-------------------------------------------------------------|
| `backend/spec_worker/worker.py`            | Job execution, re-validation, repair rounds, publish        |
| `backend/spec_worker/_prompts/`            | System / schema / task prompts                              |
| `backend/spec_worker/_ground_truth.py`, `_metadata.py` | Skeleton, forward source, config, tensor section |
| `backend/spec_worker/overlay.py`           | The per-run directory the agent writes into                 |
| `backend/spec_worker/reviewer.py`, `review_evidence.py`, `fixer.py` | Review, evidence check, Agent Fix  |
| `backend/spec_worker/work_order.py`        | What a fix run repairs, who named it, and what it answered  |
| `backend/spec_worker/campaign.py`          | The repair loop: fix → review → … and when to stop          |
| `backend/spec_worker/failover.py`, `resume.py` | Backend failover and resuming a stopped run             |
| `backend/inference/validate.py`            | The publish entry point (validate + analysis replay)        |
| `backend/arch/validate/`                   | Publish gates and structured diagnostics                    |
| `backend/arch/ops_declarations.py`             | Primitive op registry (auto-feeds the prompt)               |
| `backend/arch/components/{library,adapters,drafts}/*.yaml` | Component manifest                          |
| `backend/arch/models/*.yaml`               | Model specs (what the coding agent writes)                  |

### 6.10 Agent selection / concurrency

Per deployment:

- Env: `SPEC_AGENT_CLI=codex|claude|kimi`
- Flag: `python -m backend.api --spec-agent-cli codex`
- Env: `SPEC_AGENT_MAX_CONCURRENT=10`
- Flag: `python -m backend.api --spec-agent-max-concurrent 10`

In multi-user mode a signed-in user's runs use that user's own agent
credentials and per-task routing (account page), not the host's.

---

## 7. User-facing surfaces

The web app (`web/`, a React + TypeScript single-page app built with Vite and
served by FastAPI) has six pages. Every number on them is read from the same
evaluation (§2); no page computes its own.

| Page | Route | Answers |
|---|---|---|
| Inspector | `/` (also `/inspector.html`) | What one model is: dashboard, architecture diagram, per-block composition; compare mode for 2–5 models |
| Gallery | `/gallery.html` | How the whole library compares: release timeline, size, KV cache, and each model's decode Pareto frontier (tok/s per user against tok/s per GPU, over every layout of one node) |
| Inference | `/inference.html` | Will it fit and how fast, under a parallel deployment; sweeps |
| Playground | `/playground.html` | Module comparison, and a model editor that swaps components in a loaded model |
| Fusion | `/fusion.html` | Which vLLM / sglang fusions fire for a model |
| Kernel Bench | `/kernel-corpus.html` | Measured kernel timings, by op, shape, GPU, library and version |

### 7.1 Inspector

**Dashboard.** Model type, layer count, hidden size, total and active
parameters, checkpoint size and precision mix, published context length;
attention dims grouped by layer type, each beside its spec symbol; FFN / MoE
configuration; and the weight bytes beside the checkpoint's own bytes — the
result of the storage gate (§4).

**Architecture rendering.** `backend/rendering/builders.py` and its helper
modules expand the spec into a hierarchical node tree, every node carrying
shape, params, FLOPs. The Inspector page (`web/src/pages/Inspector.tsx`) lays
it out with ELK and renders it (`web/src/pages/BlockDag.tsx`): blocks open into
their attention / FFN / norm / residual graph, and an attention opens into a
structure view (its paths — Q, shared K/V latent, K, V, attention core,
output) or a per-op view, with each cached tensor's per-token write and read.
It is a live, expandable graph of the same evaluation, not a static image.

**Hover dual-render.** Behind every numeric value sits a sympy expression.
One walk writes both: the formula is its identity half, the number beside
it the law half read at the request's point (§2.4). Hovering shows both, e.g. a KV
cache size beside `2 * n_kv_heads * d_head * dtype_bytes * s_ctx` with the
model's dims substituted.

**Compare mode.** Two to five models side by side (`/compare` endpoint), diffing
attention type, FFN configuration, parameter distribution, per-token KV
cache and per-layer FLOPs. The old `/compare.html` link redirects here.

### 7.2 Inference

Where Inspector answers "what does this model look like", the inference page
answers "can / how do I deploy it on this card". This is the day-to-day
question for MaaS providers and chip vendors.

> This section summarizes the analyzer. For the full cost model — the
> prefill/decode roofline, why SOL is a per-op sum, fusion, and how TTFT /
> TPOT / throughput / max-batch are derived — see the
> [Inference cost model deep dive](inference_cost_model.md).

**Inputs.** A `ParallelConfig` (`backend/arch/layout/parallel_config.py`:
`tp_attention`, `tp_dense_ffn`, `tp_moe_expert`, `ep_moe`, `cp`, `dcp`, `pp`,
`dp_attention`, `dp_replicas`, …; see [parallelism](parallelism.md)); a GPU from
`backend/inference/gpu_specs.csv` (HBM capacity and bandwidth, peak BF16 / FP8
TFLOPs); batch, input and output tokens; a precision profile; and the serving
framework, which decides the fusions.

**Memory.** Per-rank weights come from the resident-weight join on the walk's
artifacts (a pipeline stage filters those artifacts, then joins); KV and
activations come from layout on the same analysis — extents stay global.
Each cached tensor carries its own storage law (`arch/eval/cache.py`): GQA K·V
grow per token, an MLA latent stores `(d_kv_lora + d_qk_rope)` per position
with no per-head fanout, a window caps at `s_window`, a recurrent state is
constant; hybrid models sum per layer type. See the
[KV deep dive](kv_cache_storage.md). A request past the published context
length (`s_max`) is flagged.

**Time.** Each leaf op is bounded by four terms — compute, memory, comm (a
collective's bytes plus a link latency per hop) and the kernel launch floor —
and a step sums its leaves with no overlap between kernels (the law as the
popovers write it: `phase_formulas.STEP_SOL_LAW`; derivation and assumptions
in the [cost model](inference_cost_model.md#the-roofline-four-bounds-per-op)).
The page shows the step split by the term that bounds each op, and the per-op
table beside it.

**Measured overlay.** `backend/inference/calibration_overlay.py` joins eligible
per-op shapes with the measured corpus. Measured time is kept beside the SOL
track rather than overwriting it; a signed-in user's private rows overlay the
shared corpus. See [measured calibration](measured_calibration.md).

**Sweeps.** The Scaling panel asks one model-level answer for every GPU,
parallel degree, batch rung and context
(`/inference/estimate-parallel-sweep`). `/inference/estimate-sweep` is the
Compare/direct row API, not a Scaling request.

### 7.3 Playground

**Module comparison.** Pick several components that fill the same role (say
MLA, DSA, CSA, HCA and KDA), each bound as a shipped model binds it, and
compare them under one fixed contract — the same hidden size, batch, context
and GPU: per-layer params, weight storage, KV per request across context
lengths, prefill / decode cost, and a compute-graph diff whose nodes are
paired by declaration. It prices a drop-in replacement, not an architecture
ranking (`backend/api/routes/playground.py`).

**Model editor.** Load a model, swap the component in any slot of any layer
group, and adjust dims; the editor names any dim the new component needs that
nothing binds, and reports old → new for every group and the whole model.

### 7.4 Fusion and Kernel Bench

The Fusion page lists the fusion plans and framework bindings and shows which
fire for a model (`/fusion/registry`, `/fusion/fired`). The Kernel Bench page
browses the measured corpus — every implementation of an op side by side,
and the same kernel across library versions (`backend/service/routes/bench.py`,
`bench_browse.py`; see [measured calibration](measured_calibration.md),
§5.4).

---

## 8. Spec authoring contract: naming convention & dtype matching

> This is the contract every spec author must follow. Violating it produces
> unmatched coverage or matching diagnostics, breaks cross-family component
> reuse, and prevents the refine loop from converging automatically.

### 8.1 Core principle: node names mirror checkpoint tensor paths

For every **leaf node with params** in a spec, its structural module path must
align with the checkpoint module path. The walk's format layer applies
the selected quant scheme's physical suffix (`.weight`, `.weight_packed`,
`qweight`, ...), and the full name is joined to the checkpoint header by
equality.

Good:

```yaml
input_layernorm:          { op: rmsnorm, ... }   # tensor: model.layers.X.input_layernorm.weight
post_attention_layernorm: { op: rmsnorm, ... }   # tensor: model.layers.X.post_attention_layernorm.weight
self_attn:                { op: mla_attention }  # internal q_a_proj/q_b_proj/...
mlp:                      { op: moe_ffn }
shared_head.head:         { op: linear, ... }    # tensor: model.layers.X.shared_head.head.weight
```

Bad — never do this:

```yaml
pre_attn_norm:    { op: rmsnorm }    # ✗ no model.layers.X.pre_attn_norm.weight exists
pre_ffn_norm:    { op: rmsnorm }     # ✗ should be post_attention_layernorm
router:          { op: linear }      # ✗ in transformers, MoE router is mlp.gate
embed:           { op: embedding }   # ✗ should be embed_tokens
```

### 8.2 Why this constraint pays off

Mirroring checkpoint names creates stable claimant groups between spec leaves
and checkpoint modules; heterogeneous leaves may aggregate to one canonical
module key. From that you get:

1. **Automatic verifiability.** Empty gated `unmatched_hf_tensors` means every
   checkpoint tensor has a spec claimant; the overall stop condition is the
   `valid` field returned by `validate()`.
2. **Per-node dtype precision.** Pull each tensor's actual dtype from the
   safetensors header (BF16 / FP8_E4M3 / INT4-packed); aggregate by leaf
   to compute mixed-precision weight bytes exactly.
3. **No translation tables.** If specs were allowed to use semantic
   aliases (`pre_attn_norm`), every spec would need a `name_map:
   spec_node → tensor_pattern` mapping — error-prone. Using tensor names
   directly removes the need entirely.
4. **Higher LLM spec-gen accuracy.** The refine prompt can directly say
   "`mlp.router` didn't match; closest tensor is `mlp.gate.weight`" —
   trivial to fix at a glance.

### 8.3 Why the matrix-of-abstractions isn't broken

Even though node names are tensor-shaped, the spec still does four things
tensor names can't:

| Aspect           | Spec provides                                          | Safetensors provides              |
|------------------|--------------------------------------------------------|-----------------------------------|
| Structure (DAG)  | ✓ parallel branches / residuals / concat / MoE routing | ✗ only a flat list                |
| Formulas         | ✓ FLOPs / params dim expressions                       | ✗ shape only, no FLOPs            |
| Component reuse  | ✓ `moe_ffn` shared across 10+ specs                    | ✗ no family-level abstraction     |
| Dim parameterization | ✓ one spec covers V3 / V3.1 / R1 at different sizes | ✗ each checkpoint stands alone   |

### 8.4 Exact matching

`backend/arch/validate/_matching.py::CheckpointJoin` joins the spec's stored
tensor names to the checkpoint header's on equality. The spec's names are
composed from declarations only: the model's `checkpoint: { root }`, each
stack's name or `checkpoint: { prefix, index }`, an op's
`checkpoint: { path }`, `checkpoint: { index: local }` on a repeated node, and
`tensor_suffix` where a tensor's stored suffix is not the op's. Nothing folds
singular/plural expert names, drops wrapper segments or guesses which tower a
name belongs to; the authored path must use the checkpoint's spelling.
Rendering dtype attachment uses the materialized tensor index in
`backend/rendering/_quant_match.py`, not a second matcher.

### 8.5 Author checklist (run through before writing a new spec)

1. List the checkpoint header's tensor names (the spec-gen prompt prints
   them grouped, each numeric segment's index set in braces).
2. Does each leaf node in your spec (excluding component-typed `op`s)
   store under one of those names, with `X` exactly where a declaration
   (`checkpoint:` prefix / `index`, unrolled `weight_copies`) indexes it?
3. If you used wrapper nodes (`block:` wrapping a moe_block), run
   `build_block_graph_data` and verify `unmatched_nodes` is empty.
4. If you used `group:` for an aux module (MTP / vision), do **not**
   flatten its contents — use `template:` to reference an inline block so
   the DAG can express parallel branches / concat / fanout.

---

## 9. The compiler lens

HuggingArch's core concepts map onto compiler concepts with unusual
precision, and the vocabulary is worth having even though the project is
deliberately not a compiler. The spec system is an IR — a closed primitive
set as the instruction vocabulary, components as expandable intrinsics,
models as modules. The spec-generation agent is an untrusted frontend whose
output is published only through the verifier (the validation gates); the
evaluation core is an interpreter that runs over symbolic workload counts,
which is textbook abstract interpretation — the same semantics over an
expression domain.
Fusion is instruction selection against a target triple (framework x
hardware); sharding is an SPMD distribution pass that borrows DTensor's own
state vocabulary; the absorbed-decode graph swap is context-driven
specialization; kernel_bench is target-machine characterization feeding a
profile-guided cost model, with the physical row key as the ABI between
the two.

Two places the analogy earns its keep. First, the classic IR disciplines
apply directly, and the project's worst bugs have been classic IR bugs: a
field dropped in lowering, an implicit fallthrough consuming the wrong
edge, an instruction modeled with the wrong semantics — all caught, and
now prevented, by verifier-style machinery (load-time lints, unknown-op
raises, coverage gates). Second, "how does a compiler solve this?" is a
legitimate first question in any design discussion here, because it
usually has a tested answer.

And one place it deliberately stops: there is no execution backend, by
design. HuggingArch lowers to *accounts* — expressions, bytes, times —
anchored to external ground truth (checkpoint bytes, measured kernels)
rather than to generated code. The goals this serves are accuracy of the
account itself, model-design assistance (the account being algebra means
design questions become equation-solving rather than parameter sweeps),
and driving kernel work (a true speed-of-light bound makes the
measured-vs-SOL gap attributable). None of those need codegen, a pass
manager, or any of the machinery a compiler carries for its own sake; the
lens is kept for its vocabulary, not its obligations.
