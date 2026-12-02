import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { Graph, ProjectDraft } from '../src/types';

let values: Map<string, string>;

const graph: Graph = { schema_version: '1.0', name: 'Local graph', nodes: [], edges: [] };

function saved(project: string, revision: number, candidate = graph): ProjectDraft {
  return {
    project_id: project, draft_revision: revision, name: candidate.name, graph_candidate: candidate,
    view: { positions: {} }, saved_at: '2026-12-02T09:20:00Z',
  };
}

beforeEach(() => {
  vi.resetModules();
  values = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
  });
});
afterEach(() => vi.unstubAllGlobals());

it('retains newer edits while associating the revision from an in-flight save', async () => {
  const { useWorkspace } = await import('../src/store');
  useWorkspace.getState().openGraph(graph);
  const id = useWorkspace.getState().activeId!;
  const snapshot = useWorkspace.getState().drafts[id];
  useWorkspace.getState().rename('New name');
  useWorkspace.getState().acceptRemoteSave(snapshot, saved('disk-id', 1));
  const current = useWorkspace.getState().drafts[id];
  expect(current.graph.name).toBe('New name');
  expect(current.remote).toEqual({ id: 'disk-id', revision: 1 });
  expect(current.needsSync).toBe(true);
  expect(JSON.parse(values.get(`neuralforge:studio:draft:${id}`)!).graph.name).toBe('New name');
});

it('retains pending browser edits when opening the associated disk project', async () => {
  const { useWorkspace } = await import('../src/store');
  useWorkspace.getState().openProject(saved('disk-id', 1));
  const id = useWorkspace.getState().activeId!;
  useWorkspace.getState().rename('Pending local edit');
  expect(useWorkspace.getState().saveDraft(id)).toBe(true);
  useWorkspace.getState().openProject(saved('disk-id', 2, { ...graph, name: 'Latest disk edit' }));
  const current = useWorkspace.getState().drafts[id];
  expect(useWorkspace.getState().activeId).toBe(id);
  expect(current.graph.name).toBe('Pending local edit');
  expect(current.remote?.revision).toBe(1);
  expect(useWorkspace.getState().storageError).toMatch(/awaiting sync/);
});

it('keeps a position change out of graph validation revisions', async () => {
  const { useWorkspace } = await import('../src/store');
  useWorkspace.getState().openGraph({ ...graph, nodes: [{ id: 'start', type: 'Input', attrs: {} }] });
  const { activeId, revision, drafts } = useWorkspace.getState();
  const original = drafts[activeId!].graph;
  useWorkspace.getState().moveNodes({ start: { x: 50, y: 75 } });
  const next = useWorkspace.getState();
  expect(next.drafts[activeId!].positions.start).toEqual({ x: 50, y: 75 });
  expect(next.drafts[activeId!].graph).toBe(original);
  expect(next.revision).toBe(revision);
});
