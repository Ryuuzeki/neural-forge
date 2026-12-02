import { afterEach, expect, it, vi } from 'vitest';
import type { ValidationJob } from '../src/api';
import type { Validation } from '../src/types';
import { createValidationQueue } from '../src/validation';

function job(revision: number): ValidationJob {
  return {
    revision, requestId: `request-${revision}`, session: { token: 'fixture', registry_revision: '1.0' },
    graph: { schema_version: '1.0', name: 'Fixture', nodes: [], edges: [] },
  };
}

function report(request: ValidationJob): Validation {
  return { revision: request.revision, request_id: request.requestId, registry_revision: '1.0', diagnostics: [], ok: true };
}

afterEach(() => vi.useRealTimers());

it('discards a stale result and queues only the latest pending revision', async () => {
  vi.useFakeTimers();
  let completeFirst: ((value: Validation) => void) | undefined;
  const send = vi.fn((request: ValidationJob) => {
    if (request.revision === 1) return new Promise<Validation>((resolve) => { completeFirst = resolve; });
    return Promise.resolve(report(request));
  });
  const apply = vi.fn();
  const fail = vi.fn();
  const queue = createValidationQueue(apply, fail, send);
  queue.schedule(job(1));
  await vi.advanceTimersByTimeAsync(180);
  queue.schedule(job(2));
  await vi.advanceTimersByTimeAsync(180);
  queue.schedule(job(3));
  await vi.advanceTimersByTimeAsync(180);
  expect(send).toHaveBeenCalledTimes(1);
  completeFirst?.(report(job(1)));
  await vi.advanceTimersByTimeAsync(1);
  expect(send.mock.calls.map(([request]) => request.revision)).toEqual([1, 3]);
  expect(apply.mock.calls.map(([result]) => result.revision)).toEqual([3]);
  expect(fail).not.toHaveBeenCalled();
});

it('rejects a response whose request ID does not match', async () => {
  vi.useFakeTimers();
  const apply = vi.fn();
  const fail = vi.fn();
  const queue = createValidationQueue(apply, fail, async (request) => ({ ...report(request), request_id: 'older-request' }));
  queue.schedule(job(9));
  await vi.advanceTimersByTimeAsync(180);
  expect(apply).not.toHaveBeenCalled();
  expect(fail).toHaveBeenCalledTimes(1);
});

it('drops a scheduled or in-flight result after switching sessions', async () => {
  vi.useFakeTimers();
  const send = vi.fn(async (request: ValidationJob) => report(request));
  const apply = vi.fn();
  const fail = vi.fn();
  const queue = createValidationQueue(apply, fail, send);
  queue.schedule(job(1));
  queue.clear();
  await vi.advanceTimersByTimeAsync(180);
  expect(send).not.toHaveBeenCalled();
  expect(apply).not.toHaveBeenCalled();
});
