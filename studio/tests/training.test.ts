import { afterEach, expect, it, vi } from 'vitest';
import { cancelRun, createRun } from '../src/api';
import { mergeRun, trainingShapeMatches } from '../src/runState';
import type { Graph, RunSnapshot, RunStatus, Tensor } from '../src/types';

const graph: Graph = {
  schema_version: '1.0', name: 'XOR candidate',
  nodes: [{ id: 'input', type: 'Input', attrs: { shape: [null, 2] } }], edges: [],
};
const output: Tensor = { shape: [null, 1], dtype: 'float32', layout: 'strided' };

function run(status: RunStatus, sequence: number, id = 'run-id'): RunSnapshot {
  return {
    status, run_id: id, dataset: 'xor', graph_digest: 'graph-digest',
    config: { device: 'cpu', epochs: 500 }, last_event_seq: sequence,
    latest_epoch: null, result: null, error: null,
  };
}

afterEach(() => vi.unstubAllGlobals());

it('uses validated output shapes and input declaration to select a training preset', () => {
  expect(trainingShapeMatches(graph, output, 'xor')).toBe(true);
  expect(trainingShapeMatches(graph, output, 'regression')).toBe(false);
  expect(trainingShapeMatches(graph, undefined, 'xor')).toBe(false);
  expect(trainingShapeMatches(graph, { ...output, shape: [null, 2] }, 'xor')).toBe(false);
});

it('ignores stale polls and status regressions while accepting a terminal result', () => {
  const cancelling = run('CANCELLING', 12);
  expect(mergeRun(cancelling, run('RUNNING', 11))).toBe(cancelling);
  expect(mergeRun(cancelling, run('RUNNING', 13))).toBe(cancelling);
  expect(mergeRun(cancelling, run('CANCELLED', 13, 'different-run'))).toBe(cancelling);
  const cancelled = run('CANCELLED', 13);
  expect(mergeRun(cancelling, cancelled)).toBe(cancelled);
  expect(mergeRun(cancelled, run('COMPLETED', 14))).toBe(cancelled);
});

it('includes the validated graph snapshot and idempotency key in run creation', async () => {
  const mockFetch = vi.fn(async (_path: string, _options: RequestInit) => Response.json(run('QUEUED', 1)));
  vi.stubGlobal('fetch', mockFetch);
  const session = { token: 'local-session', registry_revision: '1.0' };
  const created = await createRun({ graph, revision: 9, requestId: 'start-request', session }, 'graph-digest', 'xor', 'retry-key');
  expect(created.status).toBe('QUEUED');
  const [path, init] = mockFetch.mock.calls[0];
  expect(path).toBe('/api/v1/runs');
  expect(init.headers).toMatchObject({ 'X-Session-Token': 'local-session', 'X-Request-ID': 'start-request', 'Idempotency-Key': 'retry-key' });
  expect(JSON.parse(String(init.body))).toEqual({ graph, revision: 9, registry_revision: '1.0', graph_digest: 'graph-digest', dataset: 'xor' });

  await cancelRun(session, created.run_id);
  const [cancelPath, cancelInit] = mockFetch.mock.calls[1];
  expect(cancelPath).toBe('/api/v1/runs/run-id/cancel');
  expect(cancelInit).toMatchObject({ method: 'POST', body: '{}', headers: { 'X-Session-Token': 'local-session' } });
});
