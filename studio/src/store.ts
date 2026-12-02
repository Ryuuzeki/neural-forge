import { create } from 'zustand';
import { connectionError, edgeId, MAX_NODES, placeNodes } from './domain';
import type { Graph, GraphEdge, GraphNode, Point, ProjectDraft, Registry } from './types';

type SavedDraft = {
  studio_version: 1;
  id: string;
  graph: Graph;
  positions: Record<string, Point>;
  savedAt: string;
  remote?: { id: string; revision: number };
  needsSync?: boolean;
};
export type Draft = Omit<SavedDraft, 'savedAt'> & { savedAt: string | null; dirty: boolean };

const storagePrefix = 'neuralforge:studio:draft:';
const latestKey = 'neuralforge:studio:latest-draft';

function readDraft(id: string): SavedDraft | null {
  const raw = localStorage.getItem(storagePrefix + id);
  if (raw === null) return null;
  const draft = JSON.parse(raw) as SavedDraft;
  if (draft.studio_version !== 1 || draft.id !== id || typeof draft.savedAt !== 'string' ||
      typeof draft.graph?.name !== 'string' || !Array.isArray(draft.graph.nodes) ||
      !Array.isArray(draft.graph.edges) || draft.positions === null || typeof draft.positions !== 'object') {
    throw new Error('A saved browser draft has an unsupported format.');
  }
  return draft;
}

function readWorkspace(): { drafts: Record<string, Draft>; activeId: string | null; storageError: string | null } {
  const drafts: Record<string, Draft> = {};
  try {
    for (const key of Object.keys(localStorage)) {
      if (!key.startsWith(storagePrefix)) continue;
      const draft = readDraft(key.slice(storagePrefix.length));
      if (draft) drafts[draft.id] = { ...draft, dirty: false };
    }
    const latest = localStorage.getItem(latestKey);
    return { drafts, activeId: latest && drafts[latest] ? latest : null, storageError: null };
  } catch {
    return { drafts, activeId: null, storageError: 'Some saved drafts could not be read. Browser storage remains unchanged.' };
  }
}

function defaultSelection(graph: Graph) {
  return (graph.nodes.find(({ type }) => type === 'Linear') ?? graph.nodes[0])?.id ?? null;
}

type Workspace = {
  drafts: Record<string, Draft>;
  activeId: string | null;
  selectedId: string | null;
  revision: number;
  storageError: string | null;
  openGraph: (graph: Graph, positions?: Record<string, Point>) => string;
  openProject: (project: ProjectDraft) => void;
  switchDraft: (id: string) => void;
  saveDraft: (id?: string) => boolean;
  acceptRemoteSave: (snapshot: Draft, project: ProjectDraft) => void;
  select: (id: string | null) => void;
  rename: (name: string) => void;
  addNode: (node: GraphNode) => void;
  removeNode: (id: string) => void;
  changeNode: (node: GraphNode, removeEdges: string[]) => void;
  moveNodes: (positions: Record<string, Point>) => void;
  connect: (registry: Registry, edge: GraphEdge) => string | null;
  disconnect: (id: string) => void;
};

export const useWorkspace = create<Workspace>()((set, get) => {
  function update(updateDraft: (draft: Draft) => Draft, semantic = true) {
    const { drafts, activeId, revision } = get();
    if (activeId === null) return;
    const previous = drafts[activeId];
    const next = updateDraft(previous);
    if (next === previous) return;
    set({ drafts: { ...drafts, [activeId]: { ...next, dirty: true, needsSync: true } }, revision: revision + Number(semantic) });
  }

  const restored = readWorkspace();
  const active = restored.activeId ? restored.drafts[restored.activeId] : undefined;
  return {
    ...restored,
    selectedId: active ? defaultSelection(active.graph) : null,
    revision: 0,
    openGraph(graph, positions = placeNodes(graph)) {
      const id = crypto.randomUUID();
      const draft: Draft = { studio_version: 1, id, graph, positions, dirty: true, savedAt: null, needsSync: true };
      set(({ drafts, revision }) => ({
        drafts: { ...drafts, [id]: draft }, activeId: id, selectedId: defaultSelection(graph), revision: revision + 1,
      }));
      return id;
    },
    openProject(project) {
      const { drafts, revision } = get();
      const existing = Object.values(drafts).find(({ remote }) => remote?.id === project.project_id);
      if (existing?.dirty || existing?.needsSync) {
        get().switchDraft(existing.id);
        set({ storageError: 'This project has browser changes awaiting sync. The local draft is open.' });
        return;
      }
      const graph = project.graph_candidate;
      const id = existing?.id ?? crypto.randomUUID();
      const draft: Draft = {
        studio_version: 1, id, graph,
        positions: { ...placeNodes(graph), ...project.view.positions },
        dirty: false, savedAt: existing?.savedAt ?? null, needsSync: false,
        remote: { id: project.project_id, revision: project.draft_revision },
      };
      set({ drafts: { ...drafts, [id]: draft }, activeId: id, selectedId: defaultSelection(graph), revision: revision + 1, storageError: null });
      get().saveDraft(id);
    },
    switchDraft(id) {
      const { drafts, activeId, revision } = get();
      if (id === activeId || !drafts[id]) return;
      set({ activeId: id, selectedId: defaultSelection(drafts[id].graph), revision: revision + 1, storageError: null });
    },
    saveDraft(id) {
      const { drafts, activeId } = get();
      const draftId = id ?? activeId;
      if (!draftId || !drafts[draftId]) return false;
      const draft = drafts[draftId];
      try {
        const previous = readDraft(draftId);
        if ((previous?.savedAt ?? null) !== draft.savedAt) {
          set({ storageError: 'This draft changed in another tab. Open a separate copy before saving.' });
          return false;
        }
        const saved: SavedDraft = {
          studio_version: 1, id: draftId, graph: draft.graph, positions: draft.positions, savedAt: new Date().toISOString(),
          remote: draft.remote, needsSync: draft.needsSync ?? true,
        };
        localStorage.setItem(storagePrefix + draftId, JSON.stringify(saved));
        set({ drafts: { ...drafts, [draftId]: { ...saved, dirty: false } }, storageError: null });
        if (draftId === activeId) localStorage.setItem(latestKey, activeId);
        return true;
      } catch {
        set({ storageError: 'The browser recovery copy could not be saved. Keep this tab open and check browser storage.' });
        return false;
      }
    },
    acceptRemoteSave(snapshot, project) {
      const { drafts } = get();
      const active = drafts[snapshot.id];
      if (!active) return;
      const changed = active.graph !== snapshot.graph || active.positions !== snapshot.positions;
      set({ drafts: { ...drafts, [snapshot.id]: {
        ...active, dirty: changed, needsSync: changed,
        remote: { id: project.project_id, revision: project.draft_revision },
      } }, storageError: null });
      get().saveDraft(snapshot.id);
    },
    select(id) { set({ selectedId: id }); },
    rename(name) {
      update((draft) => name === draft.graph.name ? draft : { ...draft, graph: { ...draft.graph, name } });
    },
    addNode(node) {
      const { activeId, drafts } = get();
      if (activeId === null) return;
      const graph = drafts[activeId].graph;
      if (graph.nodes.length >= MAX_NODES || graph.nodes.some(({ id }) => id === node.id)) return;
      if ((node.type === 'Input' || node.type === 'Output') && graph.nodes.some(({ type }) => type === node.type)) return;
      update((draft) => ({
        ...draft,
        graph: { ...draft.graph, nodes: [...draft.graph.nodes, node] },
        positions: { ...draft.positions, [node.id]: { x: 258, y: (graph.nodes.length % 8) * 122 } },
      }));
      set({ selectedId: node.id });
    },
    removeNode(id) {
      update((draft) => {
        if (!draft.graph.nodes.some((node) => node.id === id)) return draft;
        const positions = { ...draft.positions };
        delete positions[id];
        return {
          ...draft, positions, graph: {
            ...draft.graph,
            nodes: draft.graph.nodes.filter((node) => node.id !== id),
            edges: draft.graph.edges.filter(({ from, to }) => from.node !== id && to.node !== id),
          },
        };
      });
      if (get().selectedId === id) set({ selectedId: null });
    },
    changeNode(next, removeEdges) {
      update((draft) => ({
        ...draft, graph: {
          ...draft.graph,
          nodes: draft.graph.nodes.map((node) => node.id === next.id ? next : node),
          edges: draft.graph.edges.filter((edge) => !removeEdges.includes(edgeId(edge))),
        },
      }));
    },
    moveNodes(positions) {
      update((draft) => {
        const changes = Object.entries(positions).filter(([id, point]) => point.x !== draft.positions[id]?.x || point.y !== draft.positions[id]?.y);
        return changes.length ? { ...draft, positions: { ...draft.positions, ...Object.fromEntries(changes) } } : draft;
      }, false);
    },
    connect(registry, edge) {
      const { activeId, drafts } = get();
      if (activeId === null) return 'Open a graph first.';
      const error = connectionError(drafts[activeId].graph, registry, edge);
      if (error) return error;
      update((draft) => ({ ...draft, graph: { ...draft.graph, edges: [...draft.graph.edges, edge] } }));
      return null;
    },
    disconnect(id) {
      update((draft) => ({ ...draft, graph: { ...draft.graph, edges: draft.graph.edges.filter((edge) => edgeId(edge) !== id) } }));
    },
  };
});
