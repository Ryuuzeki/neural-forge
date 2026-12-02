import { useEffect, useRef, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import { ApiError } from './api';
import { Modal } from './Modal';
import {
  exportDiagnostic, previewDiagnostic, readCapabilities, readPrivacy, runReadiness, savePrivacy,
  type Capabilities, type DiagnosticPreview, type PrivacyChoices, type PrivacySettings, type Readiness,
} from './productApi';
import type { Session } from './types';

const featureLabels: Record<string, string> = {
  'graph.validate': 'Validate graphs',
  'graph.export_python': 'Export Python',
  'projects.drafts': 'Project drafts',
  'datasets.csv': 'CSV datasets',
  'training.cpu': 'CPU training',
  'training.csv': 'CSV training',
  'training.cuda': 'CUDA training',
  'help.offline': 'Offline help',
  'updates.signed': 'Signed updates',
};

const checkLabels: Record<string, string> = {
  runtime_manifest: 'Runtime manifest',
  workspace_write: 'Workspace write',
  disk_reserve: 'Available disk space',
  loopback: 'Local engine connection',
  cpu_forward_backward: 'CPU forward and backward',
  cuda_forward_backward: 'CUDA forward and backward',
};

const readinessLabels: Record<string, string> = {
  READY_CPU: 'CPU ready',
  READY_CUDA: 'CUDA ready',
  NOT_READY: 'Runtime needs attention',
  REPAIR_REQUIRED: 'Repair required',
};

const profileLabels: Record<string, string> = {
  development: 'Development runtime',
  managed_cpu: 'Managed CPU runtime',
};

function checkLabel(status: string) {
  if (status === 'PASS') return 'Passed';
  if (status === 'FAIL') return 'Failed';
  if (status === 'SKIP' || status === 'SKIPPED' || status === 'NOT_RUN') return 'Not run';
  return status;
}

function message(reason: unknown, fallback: string) {
  return reason instanceof Error && reason.message ? reason.message : fallback;
}

function download(blob: Blob) {
  const target = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = target;
  anchor.download = 'neuralforge-diagnostics.json';
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(target), 1000);
}

export function ProductControl({ session }: { session?: Session }) {
  const [open, setOpen] = useState(false);
  const [section, setSection] = useState<'runtime' | 'privacy'>('runtime');
  const [capabilities, setCapabilities] = useState<Capabilities>();
  const [readiness, setReadiness] = useState<Readiness | null>(null);
  const [checkCuda, setCheckCuda] = useState(false);
  const [settings, setSettings] = useState<PrivacySettings>();
  const [choices, setChoices] = useState<PrivacyChoices>();
  const [preview, setPreview] = useState<DiagnosticPreview>();
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState<string>();
  const [runtimeError, setRuntimeError] = useState('');
  const [privacyError, setPrivacyError] = useState('');
  const [notice, setNotice] = useState('');
  const scope = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!open || !session) return;
    const controller = new AbortController();
    scope.current = controller;
    setCapabilities(undefined);
    setReadiness(null);
    setCheckCuda(false);
    setSettings(undefined);
    setChoices(undefined);
    setPreview(undefined);
    setConsent(false);
    setRuntimeError('');
    setPrivacyError('');
    setNotice('');
    setBusy('Loading local status…');

    void Promise.allSettled([
      readCapabilities(session, controller.signal),
      readPrivacy(session, controller.signal),
    ]).then(([status, privacy]) => {
      if (controller.signal.aborted) return;
      if (status.status === 'fulfilled') {
        setCapabilities(status.value);
        setReadiness(status.value.readiness);
      } else {
        setRuntimeError(message(status.reason, 'Could not read local capabilities.'));
      }
      if (privacy.status === 'fulfilled') {
        setSettings(privacy.value);
        setChoices(privacy.value);
      } else {
        setPrivacyError(message(privacy.reason, 'Could not read privacy preferences.'));
      }
      setBusy(undefined);
    });

    return () => {
      controller.abort();
      if (scope.current === controller) scope.current = null;
    };
  }, [open, session]);

  async function act(action: string, failure: (value: string) => void, operation: (active: Session, signal: AbortSignal) => Promise<void>) {
    const signal = scope.current?.signal;
    if (!session || !signal || signal.aborted || busy) return;
    setBusy(action);
    failure('');
    setNotice('');
    try {
      await operation(session, signal);
    } catch (error) {
      if (!signal.aborted) failure(message(error, 'The local action could not be completed.'));
    } finally {
      if (!signal.aborted) setBusy(undefined);
    }
  }

  function checkRuntime() {
    void act('Checking the runtime…', setRuntimeError, async (active, signal) => {
      const report = await runReadiness(active, signal, checkCuda);
      if (signal.aborted) return;
      setReadiness(report);
      const updated = await readCapabilities(active, signal);
      if (!signal.aborted) setCapabilities(updated);
    });
  }

  function savePreferences() {
    if (!choices) return;
    void act('Saving preferences…', setPrivacyError, async (active, signal) => {
      const saved = await savePrivacy(active, signal, {
        update_check: choices.update_check, diagnostic_share: choices.diagnostic_share,
      });
      if (signal.aborted) return;
      setSettings(saved);
      setChoices(saved);
      setNotice('Preferences saved locally.');
    });
  }

  function makePreview() {
    void act('Building the diagnostic preview…', setPrivacyError, async (active, signal) => {
      setPreview(undefined);
      setConsent(false);
      const value = await previewDiagnostic(active, signal);
      if (!signal.aborted) setPreview(value);
    });
  }

  function saveDiagnostic() {
    if (!preview || !consent) return;
    void act('Preparing the download…', setPrivacyError, async (active, signal) => {
      setConsent(false);
      try {
        const blob = await exportDiagnostic(active, signal, preview.digest);
        if (!signal.aborted) {
          download(blob);
          setPreview(undefined);
          setNotice('Diagnostic download started.');
        }
      } catch (error) {
        if (error instanceof ApiError && error.status === 409 && !signal.aborted) {
          setPreview(undefined);
          throw new Error('The preview changed. Create a new preview to review the updated report.');
        }
        throw error;
      }
    });
  }

  const dirty = Boolean(settings && choices &&
    (settings.diagnostic_share !== choices.diagnostic_share || settings.update_check !== choices.update_check));
  const working = Boolean(busy && session);

  return <>
    <button className="icon-button" type="button" aria-haspopup="dialog" aria-label="Status and privacy" title="Status and privacy" onClick={() => setOpen(true)}>
      <ShieldCheck size={17} aria-hidden="true" />
    </button>
    {open && <Modal title="Status and privacy" close={() => setOpen(false)}>
      <div className="product-switch" role="group" aria-label="Panel sections">
        <button className="action-button" type="button" aria-pressed={section === 'runtime'} onClick={() => setSection('runtime')}>Runtime</button>
        <button className="action-button" type="button" aria-pressed={section === 'privacy'} onClick={() => setSection('privacy')}>Privacy</button>
      </div>
      {!session ? <p className="muted">Reconnect the local engine to view status and privacy settings.</p> :
        <>
          {busy && <p className="muted" role="status">{busy}</p>}
          {section === 'runtime' ? <div className="product-sections">
            {runtimeError && <p className="field-error" role="alert">{runtimeError}</p>}
            <section className="product-card" aria-labelledby="product-readiness">
              <h3 id="product-readiness">Runtime check</h3>
              {capabilities && <p className="muted">{profileLabels[capabilities.runtime_profile] ?? capabilities.runtime_profile}</p>}
              {readiness ? <>
                <p role="status">{readinessLabels[readiness.status] ?? readiness.status}</p>
                <p className="muted">Studio {readiness.app_version}{readiness.runtime_version ? ' · Runtime ' + readiness.runtime_version : ''}
                  {readiness.recommended_device ? ' · Recommended device ' + readiness.recommended_device.toUpperCase() : ''}</p>
                <ul className="product-status-list">
                  {readiness.checks.map(({ id, status, code }) => <li key={id}>
                    <div><span>{checkLabels[id] ?? id}</span>{code && <small>{code}</small>}</div>
                    <strong>{checkLabel(status)}</strong>
                  </li>)}
                </ul>
              </> : <p className="muted">Run a check to verify CPU execution.</p>}
              <label className="product-check"><input type="checkbox" checked={checkCuda} disabled={working}
                onChange={(event) => setCheckCuda(event.target.checked)} /> Include a CUDA check</label>
              <button className="action-button primary" type="button" disabled={working} onClick={checkRuntime}>Run runtime check</button>
            </section>
            {capabilities && <section className="product-card" aria-labelledby="product-availability">
              <h3 id="product-availability">Feature availability</h3>
              <ul className="product-status-list">
                {capabilities.features.map((feature) => <li key={feature.feature_id}>
                  <div><span>{featureLabels[feature.feature_id] ?? feature.feature_id}</span>
                    {feature.remediation && <small>{feature.remediation}</small>}
                    {!feature.remediation && feature.reason_code && <small>{feature.reason_code}</small>}
                  </div>
                  <strong>{feature.available === true ? 'Available' : feature.available === false ? 'Unavailable' : 'Not checked'}</strong>
                </li>)}
              </ul>
            </section>}
          </div> : <div className="product-sections">
            {privacyError && <p className="field-error" role="alert">{privacyError}</p>}
            {notice && <p role="status">{notice}</p>}
            {choices && <section className="product-card" aria-labelledby="product-settings">
              <h3 id="product-settings">Local preferences</h3>
              <label className="product-select">Update check preference
                <select value={choices.update_check} disabled={working} onChange={(event) => {
                  const value = event.target.value;
                  setChoices({ ...choices, update_check: value === 'off' ? 'off' : 'manual' });
                }}><option value="manual">Manual</option><option value="off">Off</option></select>
              </label>
              <label className="product-check"><input type="checkbox" checked={choices.diagnostic_share} disabled={working}
                onChange={(event) => setChoices({ ...choices, diagnostic_share: event.target.checked })} /> Diagnostic sharing preference</label>
              <button className="action-button" type="button" disabled={!dirty || working} onClick={savePreferences}>Save preferences</button>
            </section>}
            <section className="product-card" aria-labelledby="product-diagnostics">
              <h3 id="product-diagnostics">Local diagnostics</h3>
              <p className="muted">Review the report before downloading. Studio keeps the report on this device.</p>
              <button className="action-button" type="button" disabled={working} onClick={makePreview}>Preview diagnostics</button>
              {preview && <>
                <pre className="product-preview" tabIndex={0} aria-label="Diagnostic preview">{JSON.stringify(preview.bundle, null, 2)}</pre>
                <label className="product-check"><input type="checkbox" checked={consent} disabled={working}
                  onChange={(event) => setConsent(event.target.checked)} /> I reviewed this report and choose to download it</label>
                <button className="action-button primary" type="button" disabled={!consent || working} onClick={saveDiagnostic}>Download diagnostics</button>
              </>}
            </section>
          </div>}
        </>}
    </Modal>}
  </>;
}
