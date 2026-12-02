export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type Attributes = Record<string, Json>;
export type Point = { x: number; y: number };
export type Endpoint = { node: string; port: string };
export type GraphEdge = { from: Endpoint; to: Endpoint };
export type GraphNode = { id: string; type: string; attrs: Attributes };
export type Graph = { schema_version: string; name: string; nodes: GraphNode[]; edges: GraphEdge[] };

export type FieldSchema = {
  $ref?: string;
  type?: string | string[];
  title?: string;
  description?: string;
  enum?: Json[];
  const?: Json;
  default?: Json;
  anyOf?: FieldSchema[];
  oneOf?: FieldSchema[];
};
export type AttrsSchema = { properties?: Record<string, FieldSchema>; required?: string[] };
type PortGenerator = { attribute: string; prefix: string; mode: 'integer' | 'length' };
export type Operator = {
  name: string;
  canonical_name: string;
  title?: string;
  category?: string;
  description?: string;
  input_ports: string[];
  output_ports: string[];
  input_ports_from?: PortGenerator | null;
  output_ports_from?: PortGenerator | null;
  attrs_schema: AttrsSchema;
};
export type Registry = {
  registry_revision: string;
  schema_version: string;
  schema: { $defs?: Record<string, FieldSchema> };
  operators: Operator[];
};
export type Session = { token: string; registry_revision: string };
export type Example = { id: string; name: string; graph: Graph };
export type ProjectSummary = { project_id: string; name: string; draft_revision: number; saved_at: string };
export type ProjectDraft = ProjectSummary & { graph_candidate: Graph; view: { positions?: Record<string, Point> } };

export type Tensor = { shape: (number | null)[]; dtype: string; layout: string };
export type NodeInspection = {
  id: string;
  type: string;
  outputs: Record<string, Tensor>;
  parameter_count: number;
  macs_per_sample: number | null;
};
export type Inspection = {
  node_count: number;
  edge_count: number;
  parameter_count: number;
  output: Tensor;
  nodes: NodeInspection[];
  known_macs_per_sample?: number;
  parameter_bytes?: number;
  nodes_without_mac_estimate?: string[];
  graph_digest?: string;
};
export type Diagnostic = {
  code: string;
  severity: string;
  message: string;
  node_id?: string;
  port?: string;
  json_path?: string;
  hint?: string;
};
export type Validation = {
  revision: number;
  request_id: string;
  registry_revision: string;
  graph_digest?: string;
  ok: boolean;
  diagnostics: Diagnostic[];
  inspection?: Inspection;
};

export type Dataset = 'xor' | 'regression';
export type RunStatus = 'QUEUED' | 'RUNNING' | 'CANCELLING' | 'CANCELLED' | 'COMPLETED' | 'FAILED';
export type RunMetrics = { loss: number; sample_count: number; accuracy: number | null; mae: number | null };
export type RunSnapshot = {
  run_id: string;
  status: RunStatus;
  dataset: Dataset;
  graph_digest: string;
  config: { device: 'cpu'; epochs: number };
  last_event_seq: number;
  latest_epoch: { epoch: number; train: RunMetrics; validation: RunMetrics | null } | null;
  result: {
    epochs_completed: number;
    batches_completed: number;
    metrics: RunMetrics | null;
    metric_split: 'training_fixture' | 'test' | null;
  } | null;
  error: { code: string; message: string } | null;
};
