import type { Attributes, FieldSchema, Graph, GraphEdge, GraphNode, Operator, Point, Registry } from './types';

export const MAX_NODES = 256;
export const MAX_EDGES = 1024;

export function edgeId(edge: GraphEdge) {
  return `${edge.from.node}:${edge.from.port}>${edge.to.node}:${edge.to.port}`;
}

export function resolveField(field: FieldSchema, registry: Registry): FieldSchema {
  const ref = field.$ref?.match(/^#\/\$defs\/([^/]+)$/)?.[1];
  const shared = ref ? registry.schema.$defs?.[ref] : undefined;
  return shared ? { ...shared, ...field } : field;
}

export function defaultAttrs(operator: Operator, registry: Registry): Attributes {
  const defaults: Attributes = {};
  for (const [key, schema] of Object.entries(operator.attrs_schema.properties ?? {})) {
    const field = resolveField(schema, registry);
    if (field.default !== undefined) defaults[key] = structuredClone(field.default);
  }
  return defaults;
}

export function ports(node: GraphNode, operator: Operator | undefined, direction: 'input' | 'output'): string[] {
  if (!operator) return [];
  const generator = direction === 'input' ? operator.input_ports_from : operator.output_ports_from;
  if (!generator) return direction === 'input' ? operator.input_ports : operator.output_ports;
  const value = node.attrs[generator.attribute];
  const count = generator.mode === 'length' ? (Array.isArray(value) ? value.length : 0) : value;
  if (typeof count !== 'number' || !Number.isInteger(count) || count < 2 || count > 16) return [];
  return Array.from({ length: count }, (_, i) => `${generator.prefix}${i}`);
}

export function connectionError(graph: Graph, registry: Registry, edge: GraphEdge): string | null {
  const fromNode = graph.nodes.find((node) => node.id === edge.from.node);
  const toNode = graph.nodes.find((node) => node.id === edge.to.node);
  const byType = new Map(registry.operators.map((operator) => [operator.name, operator]));
  if (!fromNode || !toNode ||
      !ports(fromNode, byType.get(fromNode.type), 'output').includes(edge.from.port) ||
      !ports(toNode, byType.get(toNode.type), 'input').includes(edge.to.port)) {
    return 'Choose an output port and an input port.';
  }
  if (fromNode.id === toNode.id) return 'A layer cannot connect to itself.';
  if (graph.edges.length >= MAX_EDGES) return 'The graph has reached 1,024 connections.';
  if (graph.edges.some((existing) => edgeId(existing) === edgeId(edge))) return 'This connection already exists.';
  if (graph.edges.some((existing) => existing.to.node === toNode.id && existing.to.port === edge.to.port)) {
    return 'The selected input port already has a connection.';
  }

  const outgoing = new Map<string, string[]>();
  for (const existing of graph.edges) {
    const targets = outgoing.get(existing.from.node) ?? [];
    targets.push(existing.to.node);
    outgoing.set(existing.from.node, targets);
  }
  const stack = [toNode.id];
  const seen = new Set<string>();
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (id === fromNode.id) return 'This connection would create a cycle.';
    if (seen.has(id)) continue;
    seen.add(id);
    stack.push(...(outgoing.get(id) ?? []));
  }
  return null;
}

export function placeNodes(graph: Graph): Record<string, Point> {
  const levels = new Map(graph.nodes.map(({ id }) => [id, 0]));
  const indegrees = new Map<string, number>();
  const outgoing = new Map<string, string[]>();
  for (const edge of graph.edges) {
    if (!levels.has(edge.from.node) || !levels.has(edge.to.node)) continue;
    indegrees.set(edge.to.node, (indegrees.get(edge.to.node) ?? 0) + 1);
    const targets = outgoing.get(edge.from.node) ?? [];
    targets.push(edge.to.node);
    outgoing.set(edge.from.node, targets);
  }
  const queue = graph.nodes.map(({ id }) => id).filter((id) => !indegrees.has(id));
  for (let index = 0; index < queue.length; index += 1) {
    const id = queue[index];
    for (const target of outgoing.get(id) ?? []) {
      const degree = (indegrees.get(target) ?? 1) - 1;
      indegrees.set(target, degree);
      levels.set(target, Math.max(levels.get(target) ?? 0, (levels.get(id) ?? 0) + 1));
      if (degree === 0) queue.push(target);
    }
  }

  const columns = new Map<number, string[]>();
  for (const [id, level] of levels) {
    const nodes = columns.get(level) ?? [];
    nodes.push(id);
    columns.set(level, nodes);
  }
  const positions: Record<string, Point> = {};
  for (const [rank, ids] of columns) {
    ids.forEach((id, index) => {
      positions[id] = { x: (index - (ids.length - 1) / 2) * 240, y: rank * 122 };
    });
  }
  return positions;
}
