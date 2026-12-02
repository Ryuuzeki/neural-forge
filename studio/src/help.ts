import type { Registry } from './types';

export type HelpLocale = 'en' | 'id';
export type HelpTopic = { id: string; title: string; body: string; keywords: string };
type Translation = Record<HelpLocale, Omit<HelpTopic, 'id'>>;

const authored: Record<string, Translation> = {
  workspace: {
    en: { title: 'Create or reopen a draft', body: 'Open Workspace to start a new draft, copy an active draft, or open a saved project. Save draft stores the architecture and canvas positions. If the engine is offline, Studio tries to keep a browser recovery copy.', keywords: 'project workspace save draft recovery' },
    id: { title: 'Buat atau buka kembali draft', body: 'Buka Workspace untuk membuat draft, menyalin draft aktif, atau membuka proyek tersimpan. Save draft menyimpan arsitektur dan posisi kanvas. Jika engine offline, Studio mencoba menyimpan salinan pemulihan di browser.', keywords: 'proyek workspace simpan draft pemulihan save' },
  },
  connect: {
    en: { title: 'Connect layers and validate a graph', body: 'Use Connect ports to select a source and target without dragging. Each required input takes one connection. Select Validate, then open Problems and choose a diagnostic to inspect the relevant layer.', keywords: 'keyboard edge ports graph E200_UNKNOWN_PORT E200_MULTIPLE_INPUT_EDGES E200_MISSING_INPUT_EDGE E200_CYCLE' },
    id: { title: 'Hubungkan layer dan validasi graph', body: 'Gunakan Connect ports untuk memilih sumber dan tujuan dengan keyboard. Setiap input wajib menerima satu koneksi. Pilih Validate, lalu pilih diagnostik di Problems untuk memeriksa layer terkait.', keywords: 'keyboard koneksi graph port E200_UNKNOWN_PORT E200_MULTIPLE_INPUT_EDGES E200_MISSING_INPUT_EDGE E200_CYCLE' },
  },
  synthetic: {
    en: { title: 'Train a synthetic example on CPU', body: 'Open the XOR classifier or Synthetic regression example in Workspace. After validation, open Training and select the corresponding dataset. Start training to see actual loss and progress. Cancel run requests a stop at a safe boundary.', keywords: 'XOR CPU training regression example loss cancel E300_RUN_SHAPE E500_RUN_BUSY' },
    id: { title: 'Latih contoh sintetis di CPU', body: 'Buka contoh XOR classifier atau Synthetic regression dari Workspace. Setelah graph valid, buka Training dan pilih dataset yang sesuai. Start training menampilkan loss dan progres aktual. Cancel run meminta worker berhenti di batas yang aman.', keywords: 'XOR CPU pelatihan regresi contoh loss batal E300_RUN_SHAPE E500_RUN_BUSY' },
  },
  datasets: {
    en: { title: 'Prepare a CSV dataset', body: 'In Datasets, import a UTF-8 CSV up to 16 MiB and specify the numeric features, target, and task. Create a split, fit preprocessing on the training partition, then open Train. Training shows train and validation metrics. The test partition stays reserved.', keywords: 'CSV dataset split imputation preprocessing test E100_DATA_ROW E300_SPLIT_LEAKAGE' },
    id: { title: 'Siapkan dataset CSV', body: 'Di Datasets, impor CSV UTF-8 hingga 16 MiB dan tentukan fitur numerik, target, serta task. Buat split, fit preprocessing pada partisi latih, lalu buka Train. Pelatihan menampilkan metrik train dan validation. Partisi test tetap disisihkan.', keywords: 'CSV dataset partisi imputasi preprocessing uji E100_DATA_ROW E300_SPLIT_LEAKAGE' },
  },
  export: {
    en: { title: 'Export the Python architecture', body: 'Validate the current graph and choose Export Python to generate a ZIP containing the model definition. The archive contains the architecture and its metadata. Trained weights and fitted preprocessing require separate artifacts.', keywords: 'Python PyTorch export ZIP E300_GRAPH_INVALID E300_GRAPH_STALE' },
    id: { title: 'Ekspor arsitektur Python', body: 'Validasi graph aktif dan pilih Export Python untuk menghasilkan ZIP berisi definisi model. Arsip memuat arsitektur dan metadatanya. Bobot hasil pelatihan dan preprocessing yang sudah di-fit memerlukan artefak terpisah.', keywords: 'Python PyTorch ekspor ZIP bobot E300_GRAPH_INVALID E300_GRAPH_STALE' },
  },
  engine: {
    en: { title: 'Reconnect to the local engine', body: 'If Studio shows Engine offline, verify the local Studio process is running and choose Reconnect engine. The guide remains readable after this page has loaded. Saving to the project catalog, validation, dataset preparation, and training require the engine.', keywords: 'engine offline reconnect runtime recovery' },
    id: { title: 'Hubungkan ulang ke engine lokal', body: 'Jika Studio menampilkan Engine offline, periksa proses Studio lokal dan pilih Reconnect engine. Panduan tetap dapat dibaca setelah halaman dimuat. Penyimpanan ke katalog proyek, validasi, persiapan data, dan training memerlukan engine.', keywords: 'engine offline runtime pemulihan sambung reconnect' },
  },
};

export function helpTopics(locale: HelpLocale, registry?: Registry): HelpTopic[] {
  const articles = Object.entries(authored).map(([id, translation]) => ({ id, ...translation[locale] }));
  for (const operator of registry?.operators ?? []) {
    const inputs = operator.input_ports_from
      ? operator.input_ports_from.prefix + '… (' + operator.input_ports_from.attribute + ')'
      : operator.input_ports.join(', ') || '—';
    const outputs = operator.output_ports_from
      ? operator.output_ports_from.prefix + '… (' + operator.output_ports_from.attribute + ')'
      : operator.output_ports.join(', ') || '—';
    const attributes = Object.keys(operator.attrs_schema.properties ?? {}).join(', ') || '—';
    articles.push({
      id: 'operator-' + operator.name, title: operator.name,
      body: locale === 'id'
        ? 'Port masuk ' + inputs + '. Port keluar ' + outputs + '. Atribut ' + attributes + '.'
        : 'Input ports ' + inputs + '. Output ports ' + outputs + '. Attributes ' + attributes + '.',
      keywords: ['operator', 'layer', operator.canonical_name, operator.category, operator.description,
        ...(operator.attrs_schema.required ?? [])].filter(Boolean).join(' '),
    });
  }
  return articles;
}

export function searchHelp(topics: HelpTopic[], query: string): HelpTopic[] {
  const terms = query.toLocaleLowerCase().trim().split(/\s+/).filter(Boolean);
  return topics.filter((topic) => {
    const fullText = [topic.title, topic.body, topic.keywords].join(' ').toLocaleLowerCase();
    return terms.every((term) => fullText.includes(term));
  });
}

export type Quickstart = { draftId: string | null; digest: string | null; trained: boolean; exported: boolean };
export type QuickstartEvent =
  | { type: 'opened'; draftId: string }
  | { type: 'validated' | 'trained' | 'exported'; draftId: string; digest: string };

const draftDigest = /^[a-f0-9]{64}$/;
export const quickstartKey = 'neuralforge:studio:quickstart:1';
export const helpLocaleKey = 'neuralforge:studio:help-locale';
export const defaultQuickstart: Quickstart = { draftId: null, digest: null, trained: false, exported: false };

export function decodeQuickstart(raw: string | null): Quickstart {
  try {
    const value: unknown = JSON.parse(raw ?? 'null');
    if (typeof value !== 'object' || !value || !('draftId' in value) || !('digest' in value)
        || !('trained' in value) || !('exported' in value)
        || typeof value.draftId !== 'string' || !value.draftId || value.draftId.length > 128
        || (value.digest !== null && (typeof value.digest !== 'string' || !draftDigest.test(value.digest)))
        || typeof value.trained !== 'boolean' || typeof value.exported !== 'boolean') return defaultQuickstart;
    return {
      draftId: value.draftId, digest: value.digest,
      trained: value.digest !== null && value.trained, exported: value.digest !== null && value.exported,
    };
  } catch {
    return defaultQuickstart;
  }
}

export function advanceQuickstart(progress: Quickstart, event: QuickstartEvent): Quickstart {
  if (event.type === 'opened') return { ...defaultQuickstart, draftId: event.draftId };
  if (event.draftId !== progress.draftId || !draftDigest.test(event.digest)) return progress;
  if (event.type === 'validated') {
    return progress.digest === event.digest ? progress : { ...defaultQuickstart, draftId: event.draftId, digest: event.digest };
  }
  return event.digest !== progress.digest || progress[event.type] ? progress : { ...progress, [event.type]: true };
}
