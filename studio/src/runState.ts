import type { Dataset, Graph, RunSnapshot, RunStatus, Tensor } from './types';

export const trainingPresets = {
  xor: { label: 'XOR classification', template: 'XOR classifier', inputWidth: 2, epochs: 500 },
  regression: { label: 'Synthetic regression', template: 'Synthetic regression', inputWidth: 1, epochs: 200 },
} as const;

const phases: Record<RunStatus, number> = {
  QUEUED: 0, RUNNING: 1, CANCELLING: 2, CANCELLED: 3, COMPLETED: 3, FAILED: 3,
};

export function activeRun(status: RunStatus) {
  return phases[status] < 3;
}

export function mergeRun(current: RunSnapshot | undefined, next: RunSnapshot): RunSnapshot | undefined {
  if (!current || current.run_id !== next.run_id) return current;
  if (!activeRun(current.status) && current.status !== next.status) return current;
  if (phases[next.status] < phases[current.status] || next.last_event_seq < current.last_event_seq) return current;
  return next;
}

export function trainingShapeMatches(graph: Graph, output: Tensor | undefined, dataset: Dataset): boolean {
  const input = graph.nodes.find(({ type }) => type === 'Input')?.attrs.shape;
  const shape = output?.shape;
  return Array.isArray(input) && input.length === 2 && input[0] === null && input[1] === trainingPresets[dataset].inputWidth &&
    Boolean(shape && shape.length === 2 && shape[0] === null && shape[1] === 1);
}
