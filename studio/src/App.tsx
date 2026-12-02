import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  Activity, ArrowRight, CheckCircle2, ChevronDown, CircleAlert, Copy, Download, FolderOpen, GitBranch, Layers3,
  Link2, LoaderCircle, Plus, Radio, RefreshCw, Save, Search, Terminal, X,
} from 'lucide-react';
import { ApiError, exportGraph, forkProject, getProject, listProjects, openSession, putProject } from './api';
import { defaultAttrs, MAX_NODES, ports } from './domain';
import { GraphCanvas, LayerIcon, tensorLabel } from './GraphCanvas';
import { HelpControl } from './HelpControl';
import { ProductControl } from './ProductControl';
import { advanceQuickstart, decodeQuickstart, defaultQuickstart, quickstartKey } from './help';
import { Inspector } from './Inspector';
import { Modal } from './Modal';
import { TrainingControl } from './TrainingControl';
import { ResearchControl } from './ResearchControl';
import { useWorkspace, type Draft } from './store';
import type { Diagnostic, Example, Graph, GraphEdge, Operator, Point, ProjectSummary, Registry, RunSnapshot, Session, Validation } from './types';
import { createValidationQueue } from './validation';

const number = new Intl.NumberFormat('en-US');

function WorkspaceModal({ drafts, activeId, examples, projects, projectError, busy, switchDraft, openGraph, loadProject, duplicateProject, close }: {
  drafts: Record<string, Draft>;
  activeId: string | null;
  examples: Example[];
  projects: ProjectSummary[];
  projectError: string | null;
  busy: boolean;
  switchDraft: (id: string) => void;
  openGraph: (graph: Graph, positions?: Record<string, Point>) => void;
  loadProject: (id: string) => void;
  duplicateProject: (id: string) => void;
  close: () => void;
}) {
  const active = activeId ? drafts[activeId] : undefined;
  const local = Object.values(drafts).filter((draft) => draft.dirty || draft.needsSync || !projects.some(({ project_id }) => project_id === draft.remote?.id));
  return <Modal title="Open workspace" close={close}>
    <div className="workspace-actions"><button className="action-button primary" type="button" disabled={busy} onClick={() => {
      openGraph({ schema_version: '1.0', name: 'Untitled architecture', nodes: [], edges: [] });
      close();
    }}><Plus size={16} /> New draft</button>
      {active && <button type="button" className="action-button" disabled={busy} onClick={() => {
        openGraph({ ...active.graph, name: `${active.graph.name.slice(0, 120)} copy` }, active.positions);
        close();
      }}><Copy size={16} /> Copy active draft</button>}
    </div>
    {projectError && <p className="workspace-modal-error" role="alert">{projectError}</p>}
    {projects.length > 0 && <section className="workspace-list" aria-label="Workspace projects">
      <h3>Saved projects</h3>
      {projects.map((project) => <div className="workspace-project" key={project.project_id}>
        <button className="workspace-entry" type="button" disabled={busy} onClick={() => loadProject(project.project_id)}>
          <FolderOpen size={18} /><span><strong>{project.name}</strong><small>Draft revision {project.draft_revision}</small></span><ArrowRight size={16} />
        </button>
        <button className="icon-button" type="button" disabled={busy} title="Duplicate saved project" aria-label={`Duplicate ${project.name}`} onClick={() => duplicateProject(project.project_id)}><Copy size={15} /></button>
      </div>)}
    </section>}
    {local.length > 0 && <section className="workspace-list" aria-label="Current drafts">
      <h3>Browser drafts</h3>
      {local.map((draft) => <button className="workspace-entry" key={draft.id} type="button" disabled={busy} onClick={() => { switchDraft(draft.id); close(); }}>
        <FolderOpen size={18} /><span><strong>{draft.graph.name || 'Untitled architecture'}</strong><small>{draft.dirty ? 'Unsaved changes' : draft.needsSync ? 'Saved in this browser · awaiting sync' : 'Browser recovery copy'}</small></span>
        {draft.id === activeId ? <CheckCircle2 size={16} /> : <ArrowRight size={16} />}
      </button>)}
    </section>}
    <section className="workspace-list" aria-label="Built-in examples">
      <h3>Built-in examples</h3>
      {examples.length ? examples.map((item) => <button className="workspace-entry" key={item.id} type="button" disabled={busy} onClick={() => { openGraph(item.graph); close(); }}>
        <GitBranch size={18} /><span><strong>{item.name}</strong><small>{item.graph.nodes.length} layers · {item.graph.edges.length} connections</small></span><ArrowRight size={16} />
      </button>) : <p className="muted">Connect to the local engine to load examples.</p>}
    </section>
  </Modal>;
}

function ConnectModal({ graph, registry, connect, close }: {
  graph: Graph;
  registry: Registry;
  connect: (edge: GraphEdge) => string | null;
  close: () => void;
}) {
  const [source, setSource] = useState('');
  const [target, setTarget] = useState('');
  const [error, setError] = useState<string | null>(null);
  const byType = new Map(registry.operators.map((operator) => [operator.name, operator]));
  function submit(event: FormEvent) {
    event.preventDefault();
    const [from, output] = source.split(':');
    const [to, input] = target.split(':');
    const problem = connect({ from: { node: from, port: output }, to: { node: to, port: input } });
    if (problem) setError(problem);
    else close();
  }

  function options(direction: 'input' | 'output') {
    return graph.nodes.flatMap((node) => ports(node, byType.get(node.type), direction).map((port) => (
      <option key={`${node.id}:${port}`} value={`${node.id}:${port}`}>{node.id} · {node.type} · {port}</option>
    )));
  }

  return <Modal title="Connect ports" close={close}>
    <form className="dialog-form" onSubmit={submit}>
      <label htmlFor="connect-from">Source output</label>
      <select id="connect-from" value={source} onChange={(event) => { setSource(event.target.value); setError(null); }}><option value="">Select a source port</option>{options('output')}</select>
      <label htmlFor="connect-to">Target input</label>
      <select id="connect-to" value={target} onChange={(event) => { setTarget(event.target.value); setError(null); }}><option value="">Select a target port</option>{options('input')}</select>
      {error && <p className="field-error" role="alert">{error}</p>}
      <div className="dialog-buttons"><button type="button" className="action-button" onClick={close}>Cancel</button><button className="action-button primary" type="submit" disabled={!source || !target}><Link2 size={16} /> Connect</button></div>
    </form>
  </Modal>;
}

function LayerLibrary({ registry, graph }: { registry?: Registry; graph?: Graph }) {
  const [query, setQuery] = useState('');
  const addNode = useWorkspace((state) => state.addNode);
  const filtered = useMemo(() => {
    const groups = new Map<string, Operator[]>();
    for (const operator of registry?.operators ?? []) {
      const group = operator.category ?? 'Layers';
      const haystack = [operator.title, operator.name, operator.canonical_name, group].join(' ').toLowerCase();
      if (!query.toLowerCase().trim().split(/\s+/).every((term) => haystack.includes(term))) continue;
      groups.set(group, [...(groups.get(group) ?? []), operator]);
    }
    return groups;
  }, [registry, query]);

  return <aside className="panel library" aria-label="Layer library">
    <h2 className="panel-heading"><Layers3 size={17} /> Layer library</h2>
    <label className="search"><Search size={16} /><input type="search" aria-label="Find a layer" value={query} placeholder="Find a layer…" onChange={(event) => setQuery(event.target.value)} /></label>
    <div className="layer-groups">
      {Array.from(filtered.entries()).map(([group, operators]) => <section key={group} aria-label={group}>
        <h3>{group.replaceAll('_', ' ')}</h3>
        {operators.map((operator) => {
          const singleton = (operator.name === 'Input' || operator.name === 'Output') && graph?.nodes.some(({ type }) => type === operator.name);
          const disabled = !graph || graph.nodes.length >= MAX_NODES || singleton;
          const label = operator.title ?? operator.name;
          return <button className="library-item" type="button" key={operator.name} disabled={disabled} aria-label={`Add ${label}`} title={singleton ? `This draft already contains ${label}` : `Add ${label}`} onClick={() => {
            if (!registry) return;
            addNode({ id: `n_${crypto.randomUUID().replaceAll('-', '').slice(0, 8)}`, type: operator.name, attrs: defaultAttrs(operator, registry) });
          }}><span className="library-glyph" data-operator={operator.name}><LayerIcon type={operator.name} size={15} /></span><span>{label}</span><Plus size={15} className="library-add" /></button>;
        })}
      </section>)}
      {filtered.size === 0 && <p className="muted">{registry ? 'No layers match your search.' : 'Connect to load the operator catalog.'}</p>}
    </div>
    {registry && <div className="library-footer"><span>{registry.operators.length} operators</span><span>Registry {registry.registry_revision}</span></div>}
  </aside>;
}

function Diagnostics({ report, waiting, error, onSelect }: {
  report: Validation | undefined;
  waiting: boolean;
  error: string | null;
  onSelect: (item: Diagnostic) => void;
}) {
  const inspection = report?.inspection;
  const diagnostics = report?.diagnostics ?? [];
  return <section className="validation-dock" aria-label="Validation and model summary">
    <div className="dock-header"><span><Terminal size={15} /> {diagnostics.length ? 'Problems' : 'Model summary'}</span>
      {waiting ? <span className="status checking"><LoaderCircle size={14} /> Validating</span> : report?.ok ? <span className="status good"><CheckCircle2 size={14} /> Validated</span> : report ? <span className="status warning"><CircleAlert size={14} /> {diagnostics.length} {diagnostics.length === 1 ? 'problem' : 'problems'}</span> : <span className="status">Awaiting validation</span>}
    </div>
    {error && <p className="validation-error" role="alert"><CircleAlert size={16} /> {error}</p>}
    {!error && inspection && <dl className="model-metrics">
      <div><dt>Parameters</dt><dd>{number.format(inspection.parameter_count)}</dd></div>
      <div><dt>Output shape</dt><dd>{tensorLabel(inspection.output)}</dd></div>
      <div><dt>Layers / edges</dt><dd>{inspection.node_count} / {inspection.edge_count}</dd></div>
      <div><dt>{inspection.nodes_without_mac_estimate?.length ? 'Known MACs / sample' : 'MACs / sample'}</dt><dd>{inspection.known_macs_per_sample === undefined ? '—' : number.format(inspection.known_macs_per_sample)}</dd></div>
    </dl>}
    {!error && diagnostics.length > 0 && <ul className="diagnostics" aria-live="polite">{diagnostics.map((item, index) => (
      <li key={`${item.code}:${item.node_id ?? ''}:${index}`}>
        <button type="button" onClick={() => onSelect(item)} disabled={!item.node_id}>
          <CircleAlert size={16} /> <span><strong>{item.message}</strong><small>{[item.node_id, item.port, item.hint].filter(Boolean).join(' · ') || item.code}</small></span>{item.node_id && <ArrowRight size={14} />}
        </button>
      </li>
    ))}</ul>}
    {!inspection && !error && diagnostics.length === 0 && <p className="dock-empty">{waiting ? 'Checking the current graph with the local engine.' : 'Validate a graph to see shapes and parameter counts.'}</p>}
  </section>;
}

export default function App() {
  const { drafts, activeId, selectedId, revision, storageError, openGraph, openProject, switchDraft, saveDraft, acceptRemoteSave, select, rename, connect } = useWorkspace();
  const draft = activeId ? drafts[activeId] : undefined;
  const graph = draft?.graph;
  const selected = graph?.nodes.find(({ id }) => id === selectedId);
  const [session, setSession] = useState<Session>();
  const [registry, setRegistry] = useState<Registry>();
  const [examples, setExamples] = useState<Example[]>([]);
  const [bootCounter, setBootCounter] = useState(0);
  const [booting, setBooting] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);
  const [check, setCheck] = useState<Validation>();
  const [waiting, setWaiting] = useState(false);
  const [validateCounter, setValidateCounter] = useState(0);
  const lastImmediate = useRef(0);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [connectionNotice, setConnectionNotice] = useState<string | null>(null);
  const [modal, setModal] = useState<'workspace' | 'connect' | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [projectRefresh, setProjectRefresh] = useState(0);
  const [projectError, setProjectError] = useState<string | null>(null);
  const [projectNotice, setProjectNotice] = useState<string | null>(null);
  const [projectBusy, setProjectBusy] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [quickstart, setQuickstart] = useState(() => {
    try {
      return decodeQuickstart(localStorage.getItem(quickstartKey));
    } catch {
      return defaultQuickstart;
    }
  });
  const queue = useMemo(() => createValidationQueue((result) => {
    setCheck(result);
    setWaiting(false);
  }, (error) => {
    setValidationError(error instanceof Error ? error.message : 'Validation could not reach the local engine.');
    setWaiting(false);
  }), []);

  useEffect(() => {
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]);
    setBooting(true);
    setBootError(null);
    setSession(undefined);
    void openSession(signal).then((result) => {
      if (controller.signal.aborted) return;
      setSession(result.session);
      setRegistry(result.registry);
      setExamples(result.examples);
      if (!useWorkspace.getState().activeId) {
        const initial = result.examples.find(({ id }) => id === 'mlp') ?? result.examples[0];
        if (initial) openGraph(initial.graph);
      }
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setBootError(error instanceof Error ? error.message : 'The local engine is offline.');
    }).finally(() => {
      if (!controller.signal.aborted) setBooting(false);
    });
    return () => controller.abort();
  }, [bootCounter, openGraph]);

  useEffect(() => {
    if (!session) { setProjects([]); return; }
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]);
    void listProjects(session, signal).then((result) => {
      if (!controller.signal.aborted) { setProjects(result.projects); setProjectError(null); }
    }).catch(() => {
      if (!controller.signal.aborted) setProjectError('The saved project list could not be loaded. Browser drafts are available.');
    });
    return () => controller.abort();
  }, [session, projectRefresh]);

  useEffect(() => {
    setValidationError(null);
    setCheck(undefined);
    if (!graph || !session) { setWaiting(false); return; }
    setWaiting(true);
    const immediate = validateCounter !== lastImmediate.current;
    lastImmediate.current = validateCounter;
    queue.schedule({ graph, session, revision, requestId: crypto.randomUUID() }, immediate ? 0 : 180);
    return () => queue.clear();
  }, [graph, queue, revision, session, validateCounter]);

  const hasDirtyDrafts = Object.values(drafts).some(({ dirty }) => dirty);
  useEffect(() => {
    if (!hasDirtyDrafts) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [hasDirtyDrafts]);

  const report = check?.revision === revision ? check : undefined;
  const graphDigest = report?.graph_digest ?? report?.inspection?.graph_digest;
  const problemNodes = useMemo(() => new Set(report?.diagnostics.flatMap(({ node_id }) => node_id ? [node_id] : []) ?? []), [report]);
  const quickstartExample = examples.find(({ id }) => id === 'xor');
  const quickstartDraft = quickstart.draftId ? drafts[quickstart.draftId] : undefined;

  useEffect(() => {
    try {
      localStorage.setItem(quickstartKey, JSON.stringify(quickstart));
    } catch {
      // Continue tracking steps in this tab.
    }
  }, [quickstart]);

  useEffect(() => {
    if (activeId && report?.ok && graphDigest && !waiting) {
      setQuickstart((progress) => advanceQuickstart(progress, { type: 'validated', draftId: activeId, digest: graphDigest }));
    }
  }, [activeId, graphDigest, report?.ok, waiting]);

  const recordCompletedTraining = useCallback((draftId: string, run: RunSnapshot) => {
    if (run.dataset === 'xor' && run.status === 'COMPLETED') {
      setQuickstart((progress) => advanceQuickstart(progress, { type: 'trained', draftId, digest: run.graph_digest }));
    }
  }, []);

  function openQuickstart() {
    if (quickstartDraft) {
      switchDraft(quickstartDraft.id);
    } else if (quickstartExample) {
      const draftId = openGraph(quickstartExample.graph);
      saveDraft(draftId);
      setQuickstart((progress) => advanceQuickstart(progress, { type: 'opened', draftId }));
    }
  }

  function makeConnection(edge: GraphEdge) {
    if (!registry) return 'Reconnect to load the operator catalog.';
    const problem = connect(registry, edge);
    setConnectionNotice(problem);
    return problem;
  }

  async function saveActiveDraft() {
    if (!draft || projectBusy) return;
    setProjectNotice(null);
    if (!session) { saveDraft(draft.id); return; }
    setProjectBusy(true);
    try {
      const saved = await putProject(session, draft);
      acceptRemoteSave(draft, saved);
      setProjectRefresh((value) => value + 1);
    } catch (error) {
      const localSaved = saveDraft(draft.id);
      const suffix = localSaved ? 'A browser recovery copy was saved.' : 'The draft is still open in this tab.';
      setProjectNotice(error instanceof ApiError && error.status === 412
        ? `The workspace draft changed on disk. Copy the active draft to save it separately. ${suffix}`
        : `The workspace draft could not be saved. ${suffix}`);
    } finally {
      setProjectBusy(false);
    }
  }

  async function loadWorkspaceProject(id: string, duplicate = false) {
    if (!session || projectBusy) return;
    setProjectBusy(true);
    setProjectError(null);
    try {
      const project = duplicate ? await forkProject(session, id) : await getProject(session, id);
      openProject(project);
      if (duplicate) setProjectRefresh((value) => value + 1);
      setModal(null);
      setProjectNotice(null);
    } catch (error) {
      setProjectError(error instanceof Error ? error.message : 'The project could not be opened.');
    } finally {
      setProjectBusy(false);
    }
  }

  async function downloadPython() {
    if (!graph || !graphDigest || !session || !report?.ok || waiting || exporting) return;
    setExporting(true);
    setProjectNotice(null);
    try {
      const archive = await exportGraph({ graph, revision, requestId: crypto.randomUUID(), session }, graphDigest);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(archive);
      link.download = 'neural-forge-model.zip';
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      if (activeId) {
        setQuickstart((progress) => advanceQuickstart(progress, { type: 'exported', draftId: activeId, digest: graphDigest }));
      }
    } catch {
      setProjectNotice('Python export failed. Validate the graph again and retry.');
    } finally {
      setExporting(false);
    }
  }

  const actionableNotice = storageError ?? bootError ?? projectNotice ?? connectionNotice;
  const saveLabel = projectBusy ? 'Working…' : 'Save draft';
  const saveIndicator = !draft ? '' : draft.dirty ? 'Unsaved draft' : draft.needsSync ? 'Saved in browser' : 'Workspace draft saved';

  return <div className="studio">
    <header className="topbar">
      <div className="brand"><span className="brand-mark"><GitBranch size={20} /></span><span>NEURAL<span className="brand-accent">FORGE</span></span></div>
      <span className="topbar-divider" aria-hidden="true" />
      <span className="product-title">Architecture Studio</span>
      <button className="action-button workspace-trigger" type="button" onClick={() => { setConnectionNotice(null); setModal('workspace'); }}><FolderOpen size={16} /> Workspace <ChevronDown size={13} /></button>
      <div className="topbar-actions">
        <span className={`connection-status${session && !validationError ? ' connected' : ''}`} role="status"><Radio size={15} /> {booting ? 'Connecting' : session && !validationError ? 'Engine online' : 'Engine offline'}</span>
        {(!session || validationError) && !booting && <button className="icon-button" type="button" aria-label="Reconnect engine" title="Reconnect engine" onClick={() => setBootCounter((value) => value + 1)}><RefreshCw size={16} /></button>}
        <button className="action-button" type="button" disabled={projectBusy || !(draft?.dirty || (session && draft?.needsSync))} onClick={() => { void saveActiveDraft(); }}><Save size={16} /> {saveLabel}</button>
        <button className="action-button" type="button" disabled={!session || !report?.ok || !graphDigest || waiting || exporting} onClick={() => { void downloadPython(); }}><Download size={16} /> {exporting ? 'Exporting…' : 'Export Python'}</button>
        <ResearchControl session={session} graph={graph} revision={revision} report={waiting ? undefined : report} />
        <TrainingControl session={session} graph={graph} draftId={activeId} revision={revision} report={waiting ? undefined : report} onCompleted={recordCompletedTraining} />
        <ProductControl session={session} />
        <HelpControl engine={booting ? 'connecting' : session && !validationError ? 'ready' : 'offline'} registry={registry}
          progress={quickstart} canOpenExample={Boolean(quickstartExample && session)} canResume={Boolean(quickstartDraft)}
          canValidate={Boolean(graph && session && activeId && activeId === quickstart.draftId)}
          openExample={openQuickstart} validate={() => setValidateCounter((value) => value + 1)} />
        <button className="action-button primary" type="button" disabled={!graph || !session} onClick={() => setValidateCounter((value) => value + 1)}><CheckCircle2 size={16} /> Validate</button>
      </div>
    </header>

    <main className="workspace-grid">
      <LayerLibrary registry={registry} graph={graph} />
      <section className="architecture" aria-label="Architecture editor">
        <header className="architecture-header">
          <div className="architecture-name"><span className="section-label"><Activity size={14} /> Architecture</span>
            {graph ? <input aria-label="Architecture name" value={graph.name} maxLength={128} onChange={(event) => rename(event.target.value)} /> : <h1>Open a workspace</h1>}
          </div>
          <div className="architecture-actions"><span className="save-indicator">{saveIndicator}</span>
            <button className="action-button" type="button" disabled={!graph || !registry || graph.nodes.length < 2} onClick={() => { setConnectionNotice(null); setModal('connect'); }}><Link2 size={16} /> Connect ports</button>
          </div>
        </header>
        {actionableNotice && <div className="workspace-notice" role="alert"><CircleAlert size={16} /><span>{actionableNotice}</span>{!storageError && !bootError && <button className="icon-button" type="button" aria-label="Dismiss workspace notice" onClick={() => { setConnectionNotice(null); setProjectNotice(null); }}><X size={15} /></button>}</div>}
        {draft ? <GraphCanvas key={draft.id} draft={draft} registry={registry} selectedId={selectedId} inspection={report?.inspection} problemNodes={problemNodes} onConnect={makeConnection} /> : <div className="graph-canvas canvas-placeholder"><FolderOpen size={34} /><p>{booting ? 'Loading the local studio' : 'Open a draft or a built-in example.'}</p><button className="action-button" type="button" onClick={() => setModal('workspace')}>Open workspace</button></div>}
        <Diagnostics report={report} waiting={waiting} error={validationError} onSelect={(issue) => { if (issue.node_id) select(issue.node_id); }} />
      </section>
      <Inspector graph={graph} selected={selected} registry={registry} inspection={report?.inspection} />
    </main>

    {modal === 'workspace' && <WorkspaceModal drafts={drafts} activeId={activeId} examples={examples} projects={projects} projectError={projectError} busy={projectBusy} switchDraft={switchDraft} openGraph={openGraph} loadProject={(id) => { void loadWorkspaceProject(id); }} duplicateProject={(id) => { void loadWorkspaceProject(id, true); }} close={() => { if (!projectBusy) setModal(null); }} />}
    {modal === 'connect' && graph && registry && <ConnectModal graph={graph} registry={registry} connect={makeConnection} close={() => setModal(null)} />}
  </div>;
}
