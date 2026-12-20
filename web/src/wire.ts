/** The backend rendering wire contract.
 *
 * These types are the TypeScript projection of `backend/rendering/projection.py`.
 * They are deliberately API-facing: presentation-only fields stay in the page
 * components that synthesize them, so the source-level contract test can
 * compare this file field-for-field with the backend TypedDicts.
 */

export type Operand = {
  producer: string;
  port?: string;
  role?: string;
  kind?: string;
  usage?: string;
  position?: number;
};

export type DeclarationCard = {
  identity: string;
  sigma: [
    string,
    string | null,
    Array<number | string>,
    boolean,
    Array<string | null>,
    string[],
    Array<string | null>,
    boolean,
    boolean,
    boolean,
    string | null,
    boolean,
    Array<[string, string, string]>
  ];
  view: boolean;
};

export type KVWrite = {
  ref: string;
  tensor: string;
  family: string | null;
  display: string | null;
  dtype: string;
  recurrent: boolean;
  bytes_per_position: number | null;
  stored: string;
  bytes_per_request: number | null;
  cache_len: number | null;
  batch: number | null;
};

export type KVRead = {
  ref: string;
  tensor: string;
  family: string | null;
  display: string | null;
  dtype: string;
  recurrent: boolean;
  bytes_per_position: number | null;
  read: string;
  bytes_per_request: number | null;
  bytes_per_step: number | null;
  cache_len: number | null;
  batch: number | null;
};

export type KVReadTerm = {
  law: string;
  bytes_per_token: number | null;
};

export type KVMark = {
  writes: KVWrite[];
  reads: KVRead[];
  write_bytes_per_token: number | null;
  state_bytes_per_request: number | null;
  read_bytes_per_token: number | null;
  read_terms: KVReadTerm[];
  read_bytes_per_step: number | null;
  cache_len: number | null;
  batch: number | null;
};

export type AbsorbedParam = {
  id: string;
  label: string;
  tensor_name: string | null;
  op: string;
  detail?: string;
  tensor_out?: string;
  weight_dtype?: string;
  weight_dtype_bytes?: number;
  weight_bytes?: number;
  _matched_tensor?: string;
  params?: number;
};

export type L1Totals = {
  flops: number | null;
  params: number | null;
  weight_bytes: number | null;
};

export type L1Box = {
  id: string;
  members: string[];
  flops: number | null;
  params: number | null;
  weight_bytes: number | null;
  ops: Record<string, number>;
  flops_symbolic: string | null;
  flops_is_law: boolean;
  label: string;
  rank: number;
  kv: KVMark | null;
};

export type L1Data = {
  available: boolean;
  reason: string | null;
  boxes: L1Box[];
  node_box: Record<string, string>;
  totals: L1Totals;
  core: string | null;
  other_merges: boolean;
};

export type BlockEdge = {
  id: string;
  src: string;
  dst: string;
  tensor: string;
  shape: string;
  port_label?: string;
  kind: string;
  src_port?: string;
  via?: string;
};

export type BlockNode = {
  id: string;
  op: string;
  label: string;
  style: string;
  operands: Operand[];
  uid?: number;
  role?: string | null;
  tensor_name?: string;
  declaration?: DeclarationCard | null;
  op_formula?: string;
  op_description?: string;
  op_formula_derived?: string;
  detail?: string;
  detail_full?: string;
  subtitle?: string;
  expandable?: boolean;
  custom_op?: boolean;
  tensor_in?: string;
  tensor_out?: string;
  tensor_in_full?: string;
  tensor_out_full?: string;
  tensor_in_symbolic?: string;
  tensor_out_symbolic?: string;
  tensor_outs?: Record<string, string>;
  has_bias?: boolean;
  weight_dtype?: string;
  weight_dtype_bytes?: number;
  weight_bytes?: number;
  _matched_tensor?: string;
  params?: number;
  storage_bytes?: number;
  flops?: number;
  flops_symbolic?: string;
  flops_law?: string;
  flops_values?: string;
  params_symbolic?: string;
  params_values?: string;
  act_dtype_bytes?: number;
  out_bytes?: number;
  access_bytes?: number;
  arithmetic_intensity?: number | null;
  absorbed_params?: AbsorbedParam[];
  kv?: KVMark;
  children?: BlockNode[];
  child_edges?: BlockEdge[];
  is_source?: boolean;
  repeat?: number;
  active?: number;
  badge?: string;
  stream_writes?: string[];
  output_port?: string;
  formal?: number;
  count?: number;
  aux_kind?: string | null;
  is_moe?: boolean;
  fused?: string;
  derived_group?: DerivedGroup;
  derived_groups?: DerivedGroups;
  hover?: string;
  l1?: L1Data;
};

export type BlockGraphEntry = {
  inputs: string[];
  outputs: string[];
  reads: string[];
  nodes: BlockNode[];
  edges: BlockEdge[];
  template: string;
  params: Record<string, string>;
};

export type BlockGraph = Record<string, BlockGraphEntry>;

export type DeclarationIdentity = {
  layer_path: number[];
  assignment_index: number | null;
  base_template: string;
};

export type DerivedDeclaration = {
  layer_path: number[];
  assignment_index: number | null;
  base_template: string;
  stream: string;
  axis: string;
};

export type DerivedHistogram = {
  visible: number;
  layers: number;
  layer_indices: number[];
};

export type DerivedGroup = {
  base_template: string;
  stream: string;
  axis: string;
  visible: number;
  declaration: DeclarationIdentity;
  stack_name: string;
  layer_indices: number[];
  count: number;
};

export type DerivedGroups = {
  declaration: DerivedDeclaration;
  histogram: DerivedHistogram[];
  layers: number;
};

export type Stage = {
  pp: number;
  rank: number;
  layers: number[];
  total_layers: number;
  label: string;
};

export type ServingGraph = {
  nodes: BlockNode[];
  edges: BlockEdge[];
  stage?: Stage;
};

export type StreamCell = {
  layer: number;
  writes: boolean;
  from?: number | string;
};

export type StreamRow = {
  name: string;
  cells: StreamCell[];
};

export type StreamSource = {
  declared: string;
  reads: Array<Array<number | string>>;
};

export type ArchSlot = {
  slot: string;
  component: string;
  description: string;
};

export type ArchLayer = {
  id?: string;
  name: string;
  type: string;
  detail?: string;
  expandable?: boolean;
  template?: string;
  description?: string;
  layers?: number[];
  variants?: ArchLayer[];
  slots?: ArchSlot[];
  cycle_blocks?: ArchLayer[];
  cycle_count?: number;
  cycle_period?: number;
  cycle_layer_range?: number[];
  is_moe?: boolean;
  stream_map?: StreamRow[];
  stream_produces?: string[];
  stream_reads?: string[];
  stream_windows?: Record<string, number | string>;
  stream_sources?: Record<string, StreamSource>;
};

export type ArchSection = {
  id?: string;
  name: string;
  type: string;
  repeat: number;
  sub_layers: ArchLayer[];
};

export type ArchitectureEdge = {
  from: string;
  to: string;
  kind: "data" | "stream";
  streams?: string[];
};

export type ArchitectureModelInput = {
  id: string;
  name: string;
};

export type ArchitectureView = {
  model_name: string;
  subtitle: string;
  badges: string[];
  model_inputs: ArchitectureModelInput[];
  layers: ArchLayer[];
  extra_sections: ArchSection[];
  edges: ArchitectureEdge[] | null;
  summary_table: Record<string, string>;
};

export type ModelConfigFact = {
  symbol: string;
  value: number;
  config: string | null;
};

export type ModelConfigFamily = {
  name: string;
  layers: number;
  dims: ModelConfigFact[];
};

export type ModelConfigSwa = {
  num_heads: number;
  num_kv_heads: number | null;
  head_dim: number | null;
  v_head_dim: number | null;
  rope_theta: number | string | null;
};

export type ModelConfigAttention = {
  type: string | null;
  families?: ModelConfigFamily[];
  model_dims?: ModelConfigFact[];
  rope_theta?: number | string | null;
  rope_scaling?: string;
  sliding_window?: number;
  swa?: ModelConfigSwa;
};

export type ModelConfigFfn = {
  type: string | null;
  intermediate_size: number | null;
  activation: string | null;
  num_experts?: number | null;
  top_k?: number | null;
  shared_experts?: number;
  moe_intermediate_size?: number | null;
  dense_layers?: number[];
  mtp_layers?: number;
};

export type ModelConfigNorm = {
  type: string;
  eps: number | string | null;
};

export type ModelConfigDim = {
  field: string;
  symbol: string;
  value: number;
};

export type ModelConfigBlockType = {
  template: string;
  label: string;
  count: number;
  attention_type: string | null;
  ffn_type: string | null;
};

export type ModelConfig = {
  model_type: string;
  model_class: string | null;
  total_params: number;
  total_active_params: number | null;
  precision: string | null;
  tied_weight: boolean | null;
  max_position_embeddings: number | null;
  dims: Record<string, number>;
  config_dims: ModelConfigDim[];
  attention: ModelConfigAttention;
  ffn: ModelConfigFfn;
  norm: ModelConfigNorm;
  block_types?: ModelConfigBlockType[];
};
