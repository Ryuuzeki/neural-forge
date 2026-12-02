import { request, requestResponse, sessionHeaders } from './api';
import type { Session } from './types';

export type FeatureAvailability = {
  feature_id: string;
  available: boolean | null;
  reason_code: string | null;
  remediation: string | null;
};

export type Readiness = {
  status: string;
  app_version: string;
  runtime_version: string | null;
  checks: Array<{ id: string; status: string; code: string | null }>;
  recommended_device: string | null;
};

export type Capabilities = {
  runtime_profile: string;
  features: FeatureAvailability[];
  readiness: Readiness | null;
};

export type PrivacyChoices = {
  update_check: 'manual' | 'off';
  diagnostic_share: boolean;
};

export type PrivacySettings = PrivacyChoices & {
  schema_version: 1;
  changed_at: string | null;
};

export type DiagnosticPreview = {
  digest: string;
  bundle: Record<string, unknown>;
};

function withSession(session: Session, signal: AbortSignal, timeout = 15000): RequestInit {
  return { headers: sessionHeaders(session), signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)]) };
}

function withJson(session: Session, signal: AbortSignal, method: 'POST' | 'PATCH', body: object): RequestInit {
  const options = withSession(session, signal, 30000);
  return {
    ...options, method, body: JSON.stringify(body),
    headers: { ...options.headers, 'Content-Type': 'application/json' },
  };
}

export function readCapabilities(session: Session, signal: AbortSignal) {
  return request<Capabilities>('/capabilities', withSession(session, signal));
}

export function runReadiness(session: Session, signal: AbortSignal, checkCuda: boolean) {
  return request<Readiness>('/readiness', withJson(session, signal, 'POST', { check_cuda: checkCuda }));
}

export function readPrivacy(session: Session, signal: AbortSignal) {
  return request<PrivacySettings>('/settings/privacy', withSession(session, signal));
}

export function savePrivacy(session: Session, signal: AbortSignal, choices: PrivacyChoices) {
  return request<PrivacySettings>('/settings/privacy', withJson(session, signal, 'PATCH', choices));
}

export function previewDiagnostic(session: Session, signal: AbortSignal) {
  return request<DiagnosticPreview>('/diagnostics/preview', withJson(session, signal, 'POST', {}));
}

export async function exportDiagnostic(session: Session, signal: AbortSignal, digest: string): Promise<Blob> {
  const response = await requestResponse('/diagnostics/export', withJson(session, signal, 'POST', {
    digest, consent: true,
  }));
  if (response.headers.get('Content-Type')?.split(';', 1)[0] !== 'application/json') {
    throw new Error('The local engine returned an invalid diagnostic file.');
  }
  return response.blob();
}
