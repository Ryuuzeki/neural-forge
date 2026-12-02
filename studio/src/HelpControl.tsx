import { useMemo, useState } from 'react';
import { CheckCircle2, Circle, CircleHelp, Search } from 'lucide-react';
import { helpLocaleKey, helpTopics, searchHelp, type HelpLocale, type Quickstart } from './help';
import { Modal } from './Modal';
import type { Registry } from './types';

const labels = {
  en: {
    title: 'Help',
    close: 'Close dialog',
    language: 'Guide language',
    quickstart: 'XOR quickstart',
    start: 'Open XOR copy',
    resume: 'Resume XOR draft',
    validate: 'Validate',
    next: 'Return to the editor to continue.',
    search: 'Search help, operators, or error codes',
    empty: 'No topics match your search.',
    operators: 'Operator reference',
    operatorUnavailable: 'Reconnect the local engine to load the operator reference.',
    status: { connecting: 'Connecting to the local engine', ready: 'Local engine ready', offline: 'Local engine offline' },
    steps: ['Open an XOR example copy', 'Validate the draft', 'Complete a CPU run in Training', 'Generate the Python ZIP'],
    done: 'Complete',
    pending: 'Pending',
  },
  id: {
    title: 'Bantuan',
    close: 'Tutup dialog',
    language: 'Bahasa panduan',
    quickstart: 'Mulai cepat dengan XOR',
    start: 'Buka salinan XOR',
    resume: 'Lanjutkan draft XOR',
    validate: 'Validasi',
    next: 'Kembali ke editor untuk melanjutkan.',
    search: 'Cari bantuan, operator, atau kode error',
    empty: 'Tidak ada topik yang cocok dengan pencarian.',
    operators: 'Referensi operator',
    operatorUnavailable: 'Hubungkan ulang engine lokal untuk memuat referensi operator.',
    status: { connecting: 'Menghubungkan ke engine lokal', ready: 'Engine lokal siap', offline: 'Engine lokal offline' },
    steps: ['Buka salinan contoh XOR', 'Validasi draft', 'Selesaikan run CPU di Training', 'Buat ZIP Python'],
    done: 'Selesai',
    pending: 'Menunggu',
  },
};

function initialLocale(): HelpLocale {
  try {
    const stored = localStorage.getItem(helpLocaleKey);
    if (stored === 'en' || stored === 'id') return stored;
  } catch {
    // The guide is usable with storage disabled.
  }
  return navigator.language.toLowerCase().startsWith('id') ? 'id' : 'en';
}

type Props = {
  engine: 'connecting' | 'ready' | 'offline';
  registry?: Registry;
  progress: Quickstart;
  canOpenExample: boolean;
  canResume: boolean;
  canValidate: boolean;
  openExample: () => void;
  validate: () => void;
};

export function HelpControl({ engine, registry, progress, canOpenExample, canResume, canValidate, openExample, validate }: Props) {
  const [open, setOpen] = useState(false);
  const [locale, setLocale] = useState(initialLocale);
  const [query, setQuery] = useState('');
  const messages = labels[locale];
  const topics = useMemo(() => helpTopics(locale, registry), [locale, registry]);
  const results = useMemo(() => searchHelp(topics, query), [topics, query]);
  const workflows = results.filter(({ id }) => !id.startsWith('operator-'));
  const operators = results.filter(({ id }) => id.startsWith('operator-'));
  const status = [Boolean(progress.draftId), Boolean(progress.digest), progress.trained, progress.exported];
  const close = () => setOpen(false);

  function chooseLocale(next: HelpLocale) {
    setLocale(next);
    try {
      localStorage.setItem(helpLocaleKey, next);
    } catch {
      // Keep the selection for this session.
    }
  }

  return <>
    <button className="icon-button" type="button" aria-haspopup="dialog" aria-label={messages.title} title={messages.title} onClick={() => setOpen(true)}>
      <CircleHelp size={17} />
    </button>
    {open && <Modal title={messages.title} close={close} lang={locale} closeLabel={messages.close}>
      <div className="help-options">
        <label htmlFor="help-locale">{messages.language}</label>
        <select id="help-locale" value={locale} onChange={(event) => chooseLocale(event.target.value as HelpLocale)}>
          <option value="en" lang="en">English</option>
          <option value="id" lang="id">Bahasa Indonesia</option>
        </select>
      </div>
      <section className="help-quickstart" aria-labelledby="help-quickstart">
        <h3 id="help-quickstart">{messages.quickstart}</h3>
        <p className="muted">{messages.status[engine]}</p>
        <ol>{messages.steps.map((step, index) => {
          const complete = status[index];
          const Icon = complete ? CheckCircle2 : Circle;
          return <li key={step}><Icon aria-hidden="true" size={15} className={complete ? 'help-complete' : undefined} />
            <span>{step}</span><small>{complete ? messages.done : messages.pending}</small></li>;
        })}</ol>
        <div className="help-actions">
          <button className="action-button primary" type="button" disabled={!canOpenExample && !canResume} onClick={() => {
            openExample();
            close();
          }}>{canResume ? messages.resume : messages.start}</button>
          {canValidate && <button className="action-button" type="button" onClick={() => {
            validate();
            close();
          }}>{messages.validate}</button>}
        </div>
        <p className="muted">{messages.next}</p>
      </section>
      <label className="search help-search">
        <Search size={16} aria-hidden="true" />
        <input type="search" value={query} placeholder={messages.search} aria-label={messages.search} onChange={(event) => setQuery(event.target.value)} />
      </label>
      <div className="help-results">
        {workflows.map((topic) => <details key={topic.id} open={Boolean(query.trim())}>
          <summary>{topic.title}</summary><p>{topic.body}</p>
        </details>)}
        {!registry && !query.trim() && <p className="muted">{messages.operatorUnavailable}</p>}
        {operators.length > 0 && <details open={Boolean(query.trim())}>
          <summary>{messages.operators} ({operators.length})</summary>
          {operators.map((topic) => <details key={topic.id}>
            <summary>{topic.title}</summary><p>{topic.body}</p>
          </details>)}
        </details>}
        {!results.length && <p className="muted" role="status">{messages.empty}</p>}
      </div>
    </Modal>}
  </>;
}
