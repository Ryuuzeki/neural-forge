import { describe, expect, it } from 'vitest';
import { connectionError, defaultAttrs, placeNodes, ports } from '../src/domain';
import type { Graph, GraphEdge, Operator, Registry } from '../src/types';

const unary: Operator = {
  name: 'Linear', canonical_name: 'Linear', input_ports: ['in'], output_ports: ['out'],
  attrs_schema: { properties: { bias: { type: 'boolean', default: true }, out_features: { type: 'integer' } }, required: ['out_features'] },
};
const split: Operator = {
  name: 'Split', canonical_name: 'Split', input_ports: ['in'], output_ports: [],
  output_ports_from: { attribute: 'sizes', prefix: 'out', mode: 'length' }, attrs_schema: {},
};
const concat: Operator = {
  name: 'Concat', canonical_name: 'Concat', input_ports: [], output_ports: ['out'],
  input_ports_from: { attribute: 'inputs_count', prefix: 'in', mode: 'integer' }, attrs_schema: {},
};
const registry: Registry = { registry_revision: '1.0', schema_version: '1.0', schema: {}, operators: [unary, split, concat] };

function edge(source: string, target: string, input = 'in', output = 'out'): GraphEdge {
  return { from: { node: source, port: output }, to: { node: target, port: input } };
}
function chain(): Graph {
  return {
    schema_version: '1.0', name: 'Operator fixture',
    nodes: ['a', 'b', 'c'].map((id) => ({ id, type: 'Linear', attrs: { out_features: 2 } })),
    edges: [edge('a', 'b'), edge('b', 'c')],
  };
}

describe('operator projection', () => {
  it('inserts only defaults defined by the registry', () => {
    expect(defaultAttrs(unary, registry)).toEqual({ bias: true });
  });

  it('expands dynamic port metadata without coercing draft values', () => {
    expect(ports({ id: 's', type: 'Split', attrs: { sizes: [2, 1, 2] } }, split, 'output')).toEqual(['out0', 'out1', 'out2']);
    expect(ports({ id: 'c', type: 'Concat', attrs: { inputs_count: 3 } }, concat, 'input')).toEqual(['in0', 'in1', 'in2']);
    expect(ports({ id: 'c', type: 'Concat', attrs: { inputs_count: '3' } }, concat, 'input')).toEqual([]);
  });
});

describe('draft graph connections', () => {
  it('accepts fan-out and rejects a new edge into an occupied input', () => {
    const graph = { ...chain(), edges: [edge('a', 'b')] };
    expect(connectionError(graph, registry, edge('a', 'c'))).toBeNull();
    expect(connectionError(graph, registry, edge('c', 'b'))).toMatch(/already has/);
  });

  it('rejects cycles, self-loops, duplicates, and unknown ports', () => {
    const graph = chain();
    expect(connectionError(graph, registry, edge('c', 'a'))).toMatch(/cycle/);
    expect(connectionError(graph, registry, edge('a', 'a'))).toMatch(/itself/);
    expect(connectionError(graph, registry, edge('a', 'b'))).toMatch(/already exists/);
    expect(connectionError(graph, registry, edge('b', 'a', 'out'))).toMatch(/Choose/);
  });

  it('lays out branches without changing NFIR', () => {
    const graph = { ...chain(), edges: [edge('a', 'b'), edge('a', 'c')] };
    const original = structuredClone(graph);
    const positions = placeNodes(graph);
    expect(positions.b.y).toBeGreaterThan(positions.a.y);
    expect(positions.b.y).toBe(positions.c.y);
    expect(positions.b.x).not.toBe(positions.c.x);
    expect(graph).toEqual(original);
  });
});
