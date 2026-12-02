import { describe, expect, test } from 'vitest';
import { advanceQuickstart, decodeQuickstart, defaultQuickstart, helpTopics, searchHelp } from '../src/help';
import type { Registry } from '../src/types';

const first = '1'.repeat(64);
const second = '2'.repeat(64);

describe('quickstart tracking', () => {
  test('accepts only the selected draft and its latest validated digest', () => {
    const open = advanceQuickstart(defaultQuickstart, { type: 'opened', draftId: 'xor-draft' });
    expect(advanceQuickstart(open, { type: 'trained', draftId: 'xor-draft', digest: first })).toBe(open);
    expect(advanceQuickstart(open, { type: 'validated', draftId: 'other', digest: first })).toBe(open);
    const validated = advanceQuickstart(open, { type: 'validated', draftId: 'xor-draft', digest: first });
    expect(advanceQuickstart(validated, { type: 'trained', draftId: 'other', digest: first })).toBe(validated);
    expect(advanceQuickstart(validated, { type: 'exported', draftId: 'xor-draft', digest: second })).toBe(validated);
    const trained = advanceQuickstart(validated, { type: 'trained', draftId: 'xor-draft', digest: first });
    const finished = advanceQuickstart(trained, { type: 'exported', draftId: 'xor-draft', digest: first });
    expect(finished).toEqual({ draftId: 'xor-draft', digest: first, trained: true, exported: true });
    expect(advanceQuickstart(finished, { type: 'validated', draftId: 'xor-draft', digest: first })).toBe(finished);
    expect(advanceQuickstart(finished, { type: 'validated', draftId: 'xor-draft', digest: second }))
      .toEqual({ draftId: 'xor-draft', digest: second, trained: false, exported: false });
  });

  test('recovers incomplete or malformed browser progress without inventing completed steps', () => {
    expect(decodeQuickstart('not-json')).toBe(defaultQuickstart);
    expect(decodeQuickstart('{"draftId":"project","digest":"invalid","trained":true,"exported":true}'))
      .toBe(defaultQuickstart);
    expect(decodeQuickstart('{"draftId":"project","digest":null,"trained":true,"exported":true}'))
      .toEqual({ ...defaultQuickstart, draftId: 'project' });
  });
});

describe('offline help index', () => {
  test('finds workflow and error references in both guide languages', () => {
    expect(searchHelp(helpTopics('en'), ' e300_run_shape ').map(({ id }) => id)).toEqual(['synthetic']);
    expect(searchHelp(helpTopics('id'), 'csv partisi').map(({ id }) => id)).toEqual(['datasets']);
    expect(searchHelp(helpTopics('id'), 'not available in the guide')).toEqual([]);
  });

  test('generates operator documentation from the loaded registry', () => {
    const registry: Registry = {
      registry_revision: '1.0', schema_version: '1.0', schema: {},
      operators: [{
        name: 'Concat', canonical_name: 'Concat', category: 'Merge',
        input_ports: [], output_ports: ['out'],
        input_ports_from: { attribute: 'ports', prefix: 'in', mode: 'integer' },
        attrs_schema: { properties: { axis: { type: 'integer' }, ports: { type: 'integer' } } },
      }],
    };
    const [topic] = searchHelp(helpTopics('en', registry), 'concat axis merge');
    expect(topic).toMatchObject({ id: 'operator-Concat', title: 'Concat' });
    expect(topic.body).toContain('in… (ports)');
    expect(topic.body).toContain('out');
  });
});
