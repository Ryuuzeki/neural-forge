import { useEffect, useRef, useState, type FormEvent } from 'react';
import { CircleAlert, Cpu, Play, Square } from 'lucide-react';
import { ApiError, cancelRun, createRun, getRun } from './api';
import { Modal } from './Modal';
import { activeRun, mergeRun, trainingPresets, trainingShapeMatches } from './runState';
import type { Dataset, Graph, RunMetrics, RunSnapshot, RunStatus, Session, Validation } from './types';

const statusLabels: Record<RunStatus, string> = {
  QUEUED: 'Queued', RUNNING: 'Running', CANCELLING: 'Cancelling',
  CANCELLED: 'Cancelled', COMPLETED: 'Completed', FAILED: 'Failed',
};
const metricNumber = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 5 });
const metricPercent = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 2 });

function Metrics({ label, values }: { label: string; values: RunMetrics }) {
  return <div className="training-metrics">
    <h4>{label}</h4>
    <dl>
      <div><dt>Loss</dt><dd>{metricNumber.format(values.loss)}</dd></div>
      {typeof values.accuracy === 'number' && <div><dt>Accuracy</dt><dd>{metricPercent.format(values.accuracy)}</dd></div>}
      {typeof values.mae === 'number' && <div><dt>MAE</dt><dd>{metricNumber.format(values.mae)}</dd></div>}
      <div><dt>Samples</dt><dd>{metricNumber.format(values.sample_count)}</dd></div>
    </dl>
  </div>;
}

function TrainingResult({ run, snapshotName }: { run: RunSnapshot; snapshotName: string }) {
  const epoch = run.result?.epochs_completed ?? run.latest_epoch?.epoch ?? 0;
  return <section className="training-result" aria-label="Run status">
    <div className="training-result-header">
      <h3>{trainingPresets[run.dataset].label}</h3>
      <span className={`training-status ${run.status.toLowerCase()}`} role="status">{statusLabels[run.status]}</span>
    </div>
    <p className="training-snapshot">{snapshotName} <span title={run.graph_digest}>{run.graph_digest.slice(0, 12)}</span></p>
    <div className="training-progress"><label htmlFor="training-progress">Epochs completed</label><span>{epoch} of {run.config.epochs}</span></div>
    <progress id="training-progress" max={run.config.epochs} value={epoch} />
    {run.result?.metrics && <Metrics label={run.result.metric_split === 'test' ? 'Test results' : 'Training fixture results'} values={run.result.metrics} />}
    {!run.result?.metrics && run.latest_epoch && <>
      <Metrics label={`Training · epoch ${run.latest_epoch.epoch}`} values={run.latest_epoch.train} />
      {run.latest_epoch.validation && <Metrics label="Validation" values={run.latest_epoch.validation} />}
    </>}
    {run.error && <p className="field-error" role="alert">Training failed ({run.error.code}).</p>}
  </section>;
}

type TrainingProps = {
  session?: Session; graph?: Graph; draftId: string | null; revision: number; report?: Validation;
  onCompleted: (draftId: string, run: RunSnapshot) => void;
};

export function TrainingControl({ session, graph, draftId, revision, report, onCompleted }: TrainingProps) {
  const [open, setOpen] = useState(false);
  const [dataset, setDataset] = useState<Dataset>('xor');
  const [epochsInput, setEpochsInput] = useState('');
  const [run, setRun] = useState<RunSnapshot>();
  const runDraftId = useRef<string | null>(null);
  const [snapshotName, setSnapshotName] = useState('');
  const [failure, setFailure] = useState<string | null>(null);
  const [pollFailure, setPollFailure] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [busy, setBusy] = useState(false);
  const submission = useRef<{ fingerprint: string; key: string } | null>(null);
  const runId = run?.run_id;
  const isActive = Boolean(run && activeRun(run.status) && !unavailable);
  const digest = report?.graph_digest ?? report?.inspection?.graph_digest;
  const current = report?.ok && report.revision === revision;
  const compatible = Boolean(current && graph && trainingShapeMatches(graph, report.inspection?.output, dataset));

  useEffect(() => {
    if (runDraftId.current && run?.status === 'COMPLETED') onCompleted(runDraftId.current, run);
  }, [onCompleted, run]);

  useEffect(() => {
    if (!session || !runId || !isActive) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll() {
      if (controller.signal.aborted || !session || !runId) return;
      let delay = 650;
      try {
        const next = await getRun(session, runId, controller.signal);
        if (controller.signal.aborted) return;
        setRun((previous) => mergeRun(previous, next));
        setPollFailure(null);
        if (!activeRun(next.status)) return;
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError && error.status === 404) {
          setUnavailable(true);
          setPollFailure('This run is no longer in the engine session. You can start a new run.');
          return;
        }
        delay = 1500;
        setPollFailure('Run status is temporarily unavailable. Studio will retry.');
      }
      timer = setTimeout(() => { void poll(); }, delay);
    }

    timer = setTimeout(() => { void poll(); }, 250);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [isActive, runId, session]);

  async function startTraining(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!session || !graph || !digest || !compatible || isActive || busy) return;
    const epochs = epochsInput.trim() ? Number(epochsInput) : undefined;
    if (epochs !== undefined && (!Number.isInteger(epochs) || epochs < 1 || epochs > 1000)) {
      setFailure('Enter a whole number of epochs from 1 to 1,000.');
      return;
    }
    const fingerprint = JSON.stringify([revision, digest, dataset, epochs]);
    if (submission.current?.fingerprint !== fingerprint) submission.current = { fingerprint, key: crypto.randomUUID() };
    setBusy(true);
    setFailure(null);
    setPollFailure(null);
    try {
      const next = await createRun({ graph, revision, requestId: crypto.randomUUID(), session }, digest, dataset, submission.current.key, epochs);
      runDraftId.current = draftId;
      setRun(next);
      setSnapshotName(graph.name);
      setUnavailable(false);
      submission.current = null;
    } catch (error) {
      setFailure(error instanceof ApiError ? error.message : 'Studio could not start training. Retry to check the request.');
    } finally {
      setBusy(false);
    }
  }

  async function stopTraining() {
    if (!session || !run || !isActive || run.status === 'CANCELLING' || busy) return;
    setBusy(true);
    setFailure(null);
    try {
      const next = await cancelRun(session, run.run_id);
      setRun((previous) => mergeRun(previous, next));
    } catch {
      setFailure('Studio could not cancel the run. Check the latest status and retry.');
    } finally {
      setBusy(false);
    }
  }

  function openPanel() {
    if (!isActive && graph && current) {
      if (trainingShapeMatches(graph, report.inspection?.output, 'xor')) setDataset('xor');
      else if (trainingShapeMatches(graph, report.inspection?.output, 'regression')) setDataset('regression');
    }
    setOpen(true);
  }

  const preset = trainingPresets[dataset];
  return <>
    <button className="action-button training-trigger" type="button" onClick={openPanel} title={run ? statusLabels[run.status] : 'Open CPU training'}>
      <Cpu size={16} /> Training{isActive && <span className="run-indicator" aria-label="Run active" />}
    </button>
    {open && <Modal title="CPU training" close={() => setOpen(false)}>
      {!isActive && <form className="training-form dialog-form" onSubmit={(event) => { void startTraining(event); }}>
        <label htmlFor="training-dataset">Dataset</label>
        <select id="training-dataset" value={dataset} onChange={(event) => { setDataset(event.target.value as Dataset); setFailure(null); }}>
          {Object.entries(trainingPresets).map(([id, details]) => <option value={id} key={id}>{details.label}</option>)}
        </select>
        <label htmlFor="training-epochs">Epochs</label>
        <input className="training-input" id="training-epochs" type="number" min={1} max={1000} step={1} value={epochsInput} placeholder={`${preset.epochs} (preset)`} onChange={(event) => setEpochsInput(event.target.value)} />
        <p className="muted">{!session ? 'Reconnect to the local engine to train.' : !current ? 'Validate the current graph before starting a run.' : !compatible ? `Open the ${preset.template} example or use B × ${preset.inputWidth} input and B × 1 output.` : 'The run uses the current validated graph snapshot.'}</p>
        <div className="training-actions"><button className="action-button primary" type="submit" disabled={!session || !digest || !compatible || busy}><Play size={15} /> {busy ? 'Starting…' : 'Start training'}</button></div>
      </form>}
      {run && <TrainingResult run={run} snapshotName={snapshotName} />}
      {pollFailure && <p className="training-error" role="status"><CircleAlert size={15} />{pollFailure}</p>}
      {failure && <p className="training-error" role="alert"><CircleAlert size={15} />{failure}</p>}
      {isActive && <div className="training-actions"><button className="action-button" type="button" disabled={busy || !session || run?.status === 'CANCELLING'} onClick={() => { void stopTraining(); }}><Square size={14} /> {run?.status === 'CANCELLING' ? 'Cancelling…' : 'Cancel run'}</button></div>}
    </Modal>}
  </>;
}
