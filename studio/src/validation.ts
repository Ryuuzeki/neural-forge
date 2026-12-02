import { type ValidationJob, validateGraph } from './api';
import type { Validation } from './types';

export function createValidationQueue(
  onResult: (result: Validation) => void,
  onError: (error: unknown) => void,
  send = validateGraph,
) {
  let active = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let latest: ValidationJob | undefined;
  let pending: ValidationJob | undefined;

  async function drain() {
    if (active || !pending) return;
    const job = pending;
    pending = undefined;
    active = true;
    try {
      const result = await send(job);
      if (job !== latest) return;
      if (result.revision !== job.revision || result.request_id !== job.requestId ||
          result.registry_revision !== job.session.registry_revision) {
        throw new Error('Validation returned a different revision. Reconnect to reload the studio session.');
      }
      onResult(result);
    } catch (error) {
      if (job === latest) onError(error);
    } finally {
      active = false;
      void drain();
    }
  }

  return {
    schedule(job: ValidationJob, delay = 180) {
      clearTimeout(timer);
      latest = job;
      pending = undefined;
      timer = setTimeout(() => {
        pending = job;
        void drain();
      }, delay);
    },
    clear() {
      clearTimeout(timer);
      latest = undefined;
      pending = undefined;
    },
  };
}
