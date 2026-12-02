import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Database, Play, Square } from 'lucide-react';
import { cancelRun, createManagedRun, getRun } from './api';
import { Modal } from './Modal';
import {
  createSplit, fitTransform, getPreparations, importDataset, listDatasets,
  type Imputation, type Method, type Preparations, type Task, type Version,
} from './researchApi';
import type { Graph, RunSnapshot, Session, Validation } from './types';

const activeStatuses = new Set(['QUEUED', 'RUNNING', 'CANCELLING']);
const empty: Preparations = { splits: [], transforms: [] };
type Props = { session?: Session; graph?: Graph; revision: number; report?: Validation };
type Tab = 'import' | 'prepare' | 'train';

function shapeMatches(graph: Graph | undefined, report: Validation | undefined, version: Version) {
  const input = graph?.nodes.find((node) => node.type === 'Input');
  const inferred = report?.inspection?.nodes.find((node) => node.id === input?.id)?.outputs.out;
  const output = report?.inspection?.output.shape;
  const width = version.task === 'multiclass' ? version.classes.length : 1;
  return inferred?.shape.length === 2 && inferred.shape[1] === version.feature_columns.length
    && output?.length === 2 && output[1] === width;
}

export function ResearchControl({ session, graph, revision, report }: Props) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<Tab>('import');
  const [versions, setVersions] = useState<Version[]>([]);
  const [versionId, setVersionId] = useState('');
  const [preparations, setPreparations] = useState<Preparations>(empty);
  const [splitId, setSplitId] = useState('');
  const [transformId, setTransformId] = useState('');
  const [method, setMethod] = useState<Method>('random');
  const [imputation, setImputation] = useState<Imputation>('error');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [run, setRun] = useState<RunSnapshot>();
  const submission = useRef<{ fingerprint: string; key: string } | null>(null);
  const running = Boolean(run && activeStatuses.has(run.status));
  const runId = run?.run_id;
  const version = versions.find((item) => item.version_id === versionId);
  const split = preparations.splits.find((item) => item.split_id === splitId);
  const transforms = preparations.transforms.filter((item) => item.fit_split_id === splitId);
  const fitted = transforms.find((item) => item.transform_id === transformId);
  const digest = report?.ok && report.revision === revision ? report.graph_digest : undefined;
  const compatible = Boolean(version && digest && shapeMatches(graph, report, version));

  useEffect(() => {
    if (!session || !runId || !running) return;
    const stop = new AbortController();
    let timer: number;
    async function poll() {
      try {
        const next = await getRun(session!, runId!, stop.signal);
        if (stop.signal.aborted) return;
        setRun((current) => current?.run_id === next.run_id && current.last_event_seq > next.last_event_seq ? current : next);
        setError((current) => current === 'Run status could not be read. Studio will retry.' ? '' : current);
        if (!activeStatuses.has(next.status)) return;
      } catch {
        if (!stop.signal.aborted) setError('Run status could not be read. Studio will retry.');
      }
      if (!stop.signal.aborted) timer = window.setTimeout(() => { void poll(); }, 700);
    }
    timer = window.setTimeout(() => { void poll(); }, 700);
    return () => { stop.abort(); window.clearTimeout(timer); };
  }, [session, runId, running]);

  async function action(work: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      await work();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'The dataset operation failed.');
    } finally {
      setBusy(false);
    }
  }

  async function loadSelection(id: string) {
    if (!session) return;
    setVersionId(id);
    setPreparations(empty);
    setSplitId('');
    setTransformId('');
    setMethod('random');
    if (!id) return;
    const next = await getPreparations(session, id);
    setPreparations(next);
    const latest = next.splits[0]?.split_id ?? '';
    setSplitId(latest);
    setTransformId(next.transforms.find((item) => item.fit_split_id === latest)?.transform_id ?? '');
  }

  function openPanel() {
    setOpen(true);
    if (!session) return;
    void action(async () => {
      const response = await listDatasets(session);
      setVersions(response.versions);
      const latest = response.versions.find((item) => item.version_id === versionId) ?? response.versions[0];
      if (latest) {
        await loadSelection(latest.version_id);
      }
    });
  }

  function submitImport(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session) return;
    const form = new FormData(event.currentTarget);
    const file = form.get('csv');
    if (!(file instanceof File) || !file.size || file.size > 16 * 1024 * 1024) {
      setError('Choose a nonempty CSV file of at most 16 MiB.');
      return;
    }
    const value = (name: string) => String(form.get(name) ?? '').trim();
    const group = value('group');
    const time = value('time');
    const license = value('license');
    void action(async () => {
      const saved = await importDataset(session, file, {
        name: value('name'), task: value('task') as Task,
        feature_columns: value('features').split(/\r?\n/).map((item) => item.trim()).filter(Boolean),
        target_column: value('target'), ...(group ? { group_column: group } : {}),
        ...(time ? { time_column: time } : {}), ...(license ? { license } : {}),
      });
      const response = await listDatasets(session);
      setVersions(response.versions);
      await loadSelection(saved.version_id);
      setTab('prepare');
    });
  }

  function submitSplit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || !version) return;
    const seed = Number(new FormData(event.currentTarget).get('seed'));
    void action(async () => {
      const result = await createSplit(session, version.version_id, method, seed);
      const next = await getPreparations(session, version.version_id);
      setPreparations(next);
      setSplitId(result.split_id);
      setTransformId(next.transforms.find((item) => item.fit_split_id === result.split_id)?.transform_id ?? '');
    });
  }

  function submitFit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || !version || !split) return;
    const standardize = new FormData(event.currentTarget).get('standardize') === 'on';
    void action(async () => {
      const result = await fitTransform(session, version.version_id, split.split_id, imputation, standardize);
      setPreparations(await getPreparations(session, version.version_id));
      setTransformId(result.transform_id);
    });
  }

  function submitRun(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || !graph || !version || !fitted || !split || !digest || running || !compatible) return;
    const epochs = Number(new FormData(event.currentTarget).get('epochs'));
    if (!Number.isInteger(epochs) || epochs < 1 || epochs > 100) return;
    const reference = { version_id: version.version_id, split_id: split.split_id, transform_id: fitted.transform_id, epochs };
    const fingerprint = JSON.stringify([digest, reference]);
    if (submission.current?.fingerprint !== fingerprint) {
      submission.current = { fingerprint, key: crypto.randomUUID() };
    }
    const key = submission.current.key;
    void action(async () => {
      const next = await createManagedRun({ session, graph, revision, requestId: crypto.randomUUID() }, digest, key, reference);
      setRun(next);
      submission.current = null;
    });
  }

  return <>
    <button className="action-button" type="button" disabled={!session} onClick={openPanel}>
      <Database size={16} /> Datasets
    </button>
    {open && <Modal title="Datasets" close={() => setOpen(false)}>
      <div className="research-tabs" aria-label="Dataset tools">
        <button className="action-button" type="button" aria-pressed={tab === 'import'} onClick={() => setTab('import')}>Import</button>
        <button className="action-button" type="button" aria-pressed={tab === 'prepare'} onClick={() => setTab('prepare')}>Prepare</button>
        <button className="action-button" type="button" aria-pressed={tab === 'train'} onClick={() => setTab('train')}>Train</button>
      </div>
      {error && <p className="field-error" role="alert">{error}</p>}
      {busy && <p className="muted" role="status">Working…</p>}
      {tab === 'import' && <form className="dialog-form research-form" onSubmit={submitImport}>
        <label>Dataset name <input name="name" maxLength={128} required /></label>
        <label>CSV file <input name="csv" type="file" accept=".csv,text/csv" required /></label>
        <label>Task <select name="task"><option value="regression">Regression</option><option value="binary">Binary classification</option><option value="multiclass">Multiclass classification</option></select></label>
        <label>Feature columns, one per line <textarea name="features" rows={2} required /></label>
        <label>Target column <input name="target" maxLength={128} required /></label>
        <details><summary>Optional metadata</summary>
          <div className="research-form"><label>Group column <input name="group" maxLength={128} /></label>
            <label>Numeric time column <input name="time" maxLength={128} /></label>
            <label>License label <input name="license" maxLength={256} /></label></div>
        </details>
        <button className="action-button primary" type="submit" disabled={busy}>Import CSV</button>
      </form>}
      {tab !== 'import' && <div className="research-form">
        {versions.length ? <label>Dataset version <select value={versionId} disabled={busy}
          onChange={(event) => { const id = event.target.value; void action(() => loadSelection(id)); }}>
          <option value="">Choose a stored dataset</option>
          {versions.map((item) => <option key={item.version_id} value={item.version_id}>{item.name} · {item.version_id.slice(0, 8)}</option>)}
        </select></label> : <p className="muted">Import a CSV to prepare a dataset.</p>}
        {version && <p className="muted">{version.sample_count} samples · {version.feature_columns.length} features · {version.task}</p>}
        {version && tab === 'prepare' && <form className="dialog-form research-form" onSubmit={submitSplit}>
          <label>Split policy <select value={method} onChange={(event) => setMethod(event.target.value as Method)}>
            <option value="random">Seeded random</option>
            <option value="stratified" disabled={version.task === 'regression'}>Stratified</option>
            <option value="group" disabled={!version.group_column}>Group</option>
            <option value="temporal" disabled={!version.time_column}>Temporal</option>
          </select></label>
          <label>Split seed <input name="seed" type="number" min={0} max={Number.MAX_SAFE_INTEGER} step={1} defaultValue={42} required /></label>
          <button className="action-button" type="submit" disabled={busy}>Create 70 / 15 / 15 split</button>
        </form>}
        {preparations.splits.length > 0 && <label>Stored split <select value={splitId} disabled={busy} onChange={(event) => {
          const id = event.target.value;
          setSplitId(id);
          setTransformId(preparations.transforms.find((item) => item.fit_split_id === id)?.transform_id ?? '');
        }}>
          {preparations.splits.map((item) => <option key={item.split_id} value={item.split_id}>{item.method} · seed {item.seed} · {item.split_id.slice(0, 8)}</option>)}
        </select></label>}
        {split && <p className="muted">Train {split.train_count} · Validation {split.val_count} · Test {split.test_count}</p>}
        {split && tab === 'prepare' && <form className="dialog-form research-form" onSubmit={submitFit}>
          <label>Missing values <select value={imputation} onChange={(event) => setImputation(event.target.value as Imputation)}>
            <option value="error">Reject missing values</option><option value="mean">Train mean</option><option value="median">Train median</option>
          </select></label>
          <label className="research-check"><input type="checkbox" name="standardize" defaultChecked /> Standardize from train statistics</label>
          <button className="action-button primary" type="submit" disabled={busy}>Fit preprocessing</button>
        </form>}
        {transforms.length > 0 && <label>Fitted preprocessing <select value={transformId} disabled={busy} onChange={(event) => setTransformId(event.target.value)}>
          {transforms.map((item) => <option key={item.transform_id} value={item.transform_id}>{item.imputation} · {item.standardize ? 'standardized' : 'original scale'} · {item.transform_id.slice(0, 8)}</option>)}
        </select></label>}
        {tab === 'train' && <>
          {version && !compatible && <p className="muted">Validate a graph with {version.feature_columns.length} inputs and {version.task === 'multiclass' ? version.classes.length : 1} output units.</p>}
          <p className="muted">CPU training reports train and validation metrics. The test set stays reserved.</p>
          <form className="dialog-form research-form" onSubmit={submitRun}>
            <label>Epochs <input name="epochs" type="number" min={1} max={100} step={1} defaultValue={50} required /></label>
            <button className="action-button primary" type="submit" disabled={!compatible || !fitted || !split || running || busy}><Play size={15} /> Start dataset training</button>
          </form>
          {run && <section className="training-result" aria-label="Dataset run">
            <p role="status">{run.status}</p>
            {run.latest_epoch && <p>Epoch {run.latest_epoch.epoch} · Train loss {run.latest_epoch.train.loss.toPrecision(5)}{run.latest_epoch.validation && ' · Validation loss ' + run.latest_epoch.validation.loss.toPrecision(5)}</p>}
            {run.error && <p className="field-error">{run.error.code}</p>}
            {running && <button className="action-button" type="button" disabled={busy || run.status === 'CANCELLING'} onClick={() => {
              if (session && runId) void action(async () => setRun(await cancelRun(session, runId)));
            }}><Square size={15} /> Cancel dataset run</button>}
          </section>}
        </>}
      </div>}
    </Modal>}
  </>;
}
