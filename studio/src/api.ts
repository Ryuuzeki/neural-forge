import type { Dataset, Example, Graph, Point, ProjectDraft, ProjectSummary, Registry, RunSnapshot, Session, Validation } from './types';

const apiPrefix = '/api/v1';

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

export async function requestResponse(url: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`${apiPrefix}${url}`, {
    cache: 'no-store',
    ...init,
    headers: { Accept: 'application/json', ...init?.headers },
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new ApiError(typeof payload?.message === 'string' ? payload.message : `Studio API returned ${response.status}.`, response.status);
  }
  return response;
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await requestResponse(url, init);
  return response.json() as Promise<T>;
}

export function sessionHeaders(session: Session): Record<string, string> {
  return { 'X-Session-Token': session.token, 'X-Request-ID': crypto.randomUUID() };
}

export function listProjects(session: Session, signal?: AbortSignal) {
  return request<{ projects: ProjectSummary[] }>('/projects', { headers: sessionHeaders(session), signal });
}

export function getProject(session: Session, projectId: string) {
  return request<ProjectDraft>(`/projects/${encodeURIComponent(projectId)}/draft`, {
    headers: sessionHeaders(session), signal: AbortSignal.timeout(15000),
  });
}

export function putProject(session: Session, draft: { graph: Graph; positions: Record<string, Point>; remote?: { id: string; revision: number } }) {
  return request<ProjectDraft>(draft.remote ? `/projects/${encodeURIComponent(draft.remote.id)}/draft` : '/projects', {
    method: draft.remote ? 'PUT' : 'POST',
    headers: { ...sessionHeaders(session), 'Content-Type': 'application/json', ...(draft.remote ? { 'If-Match': `"${draft.remote.revision}"` } : {}) },
    signal: AbortSignal.timeout(15000),
    body: JSON.stringify({ graph_candidate: draft.graph, view: { positions: draft.positions } }),
  });
}

export function forkProject(session: Session, projectId: string) {
  return request<ProjectDraft>(`/projects/${encodeURIComponent(projectId)}/duplicate`, {
    method: 'POST', headers: { ...sessionHeaders(session), 'Content-Type': 'application/json' },
    body: '{}', signal: AbortSignal.timeout(15000),
  });
}

export async function openSession(signal: AbortSignal) {
  const [session, registry, examples] = await Promise.all([
    request<Session>('/session', { signal }),
    request<Registry>('/registry', { signal }),
    request<{ examples: Example[] }>('/examples', { signal }),
  ]);
  if (registry.registry_revision !== session.registry_revision || registry.schema_version !== '1.0') {
    throw new Error('The operator registry changed. Reconnect to reload the NFIR catalog.');
  }
  return { session, registry, examples: examples.examples };
}

export type ValidationJob = {
  graph: Graph;
  revision: number;
  requestId: string;
  session: Session;
};

function graphSubmission(job: ValidationJob, graphDigest?: string, fields?: Record<string, unknown>): RequestInit {
  return {
    method: 'POST',
    signal: AbortSignal.timeout(15000),
    headers: {
      'Content-Type': 'application/json',
      'X-Session-Token': job.session.token,
      'X-Request-ID': job.requestId,
    },
    body: JSON.stringify({
      graph: job.graph,
      revision: job.revision,
      registry_revision: job.session.registry_revision,
      ...(graphDigest ? { graph_digest: graphDigest } : {}),
      ...fields,
    }),
  };
}

export function validateGraph(job: ValidationJob) {
  return request<Validation>('/graphs/validate', graphSubmission(job));
}

export async function exportGraph(job: ValidationJob, graphDigest: string): Promise<Blob> {
  const options = graphSubmission(job, graphDigest);
  const response = await requestResponse('/graphs/export', {
    ...options, headers: { ...options.headers, Accept: 'application/zip' },
  });
  if (response.headers.get('Content-Type')?.split(';', 1)[0] !== 'application/zip') {
    throw new Error('The local engine returned an invalid export.');
  }
  return response.blob();
}

export function createRun(job: ValidationJob, graphDigest: string, dataset: Dataset, idempotencyKey: string, epochs?: number) {
  const options = graphSubmission(job, graphDigest, { dataset, epochs });
  return request<RunSnapshot>('/runs', { ...options, headers: { ...options.headers, 'Idempotency-Key': idempotencyKey } });
}

export function createManagedRun(job: ValidationJob, digest: string, key: string, reference: {
  version_id: string; split_id: string; transform_id: string; epochs: number;
}) {
  const options = graphSubmission(job, digest, { dataset: 'managed_csv', ...reference });
  return request<RunSnapshot>('/runs', { ...options, headers: { ...options.headers, 'Idempotency-Key': key } });
}

export function getRun(session: Session, id: string, signal: AbortSignal) {
  return request<RunSnapshot>(`/runs/${encodeURIComponent(id)}`, {
    headers: sessionHeaders(session), signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
  });
}

export function cancelRun(session: Session, id: string) {
  return request<RunSnapshot>(`/runs/${encodeURIComponent(id)}/cancel`, {
    method: 'POST', headers: { ...sessionHeaders(session), 'Content-Type': 'application/json' },
    body: '{}', signal: AbortSignal.timeout(15000),
  });
}
