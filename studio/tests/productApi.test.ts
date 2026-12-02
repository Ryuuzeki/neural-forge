import { afterEach, expect, test, vi } from 'vitest';
import { exportDiagnostic, previewDiagnostic, runReadiness } from '../src/productApi';

const session = { token: 'local-session-token', registry_revision: '1.0' };
const signal = new AbortController().signal;

afterEach(() => vi.unstubAllGlobals());

test('the runtime check sends an explicit device choice to the authenticated local API', async () => {
  const response = { status: 'READY_CPU', recommended_device: 'cpu' };
  const fetch = vi.fn().mockResolvedValue(Response.json(response));
  vi.stubGlobal('fetch', fetch);

  await expect(runReadiness(session, signal, false)).resolves.toEqual(response);
  expect(fetch).toHaveBeenCalledWith('/api/v1/readiness', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ check_cuda: false }),
    headers: expect.objectContaining({
      'Content-Type': 'application/json', 'X-Session-Token': session.token, 'X-Request-ID': expect.any(String),
    }),
  }));
});

test('the local download sends the reviewed preview digest and separate consent', async () => {
  const bundle = { bundle_version: 1, platform: 'Windows' };
  const preview = { digest: 'a'.repeat(64), bundle };
  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json(preview))
    .mockResolvedValueOnce(Response.json(bundle));
  vi.stubGlobal('fetch', fetch);

  await expect(previewDiagnostic(session, signal)).resolves.toEqual(preview);
  const saved = await exportDiagnostic(session, signal, preview.digest);
  expect(JSON.parse(await saved.text())).toEqual(bundle);
  expect(fetch).toHaveBeenNthCalledWith(1, '/api/v1/diagnostics/preview', expect.objectContaining({
    method: 'POST', body: '{}',
  }));
  expect(fetch).toHaveBeenNthCalledWith(2, '/api/v1/diagnostics/export', expect.objectContaining({
    method: 'POST', body: JSON.stringify({ digest: preview.digest, consent: true }),
  }));
});

test('an unexpected diagnostic download format is rejected before saving', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<p>unexpected</p>', {
    headers: { 'Content-Type': 'text/html' },
  })));

  await expect(exportDiagnostic(session, signal, 'a'.repeat(64))).rejects.toThrow('invalid diagnostic file');
});
