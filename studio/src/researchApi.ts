import { request, sessionHeaders } from './api';
import type { Session } from './types';

export type Task = 'regression' | 'binary' | 'multiclass';
export type Method = 'random' | 'stratified' | 'group' | 'temporal';
export type Imputation = 'error' | 'mean' | 'median';
export type DatasetImport = {
  name: string; task: Task; feature_columns: string[]; target_column: string;
  group_column?: string; time_column?: string; license?: string;
};
export type Version = DatasetImport & {
  version_id: string; manifest_digest: string; source_digest: string;
  sample_count: number; classes: string[];
};
export type Split = {
  split_id: string; method: Method; seed: number; train_count: number;
  val_count: number; test_count: number;
};
export type Transform = {
  transform_id: string; fit_split_id: string; imputation: Imputation;
  standardize: boolean; constant_columns: number;
};
export type Preparations = { splits: Split[]; transforms: Transform[] };

export function listDatasets(session: Session) {
  return request<{ versions: Version[] }>('/datasets', {
    headers: sessionHeaders(session), signal: AbortSignal.timeout(15000),
  });
}

export function importDataset(session: Session, file: File, schema: DatasetImport) {
  return request<Version>('/datasets/import', {
    method: 'POST', body: file, signal: AbortSignal.timeout(45000),
    headers: { ...sessionHeaders(session), 'Content-Type': 'text/csv',
      'X-Dataset-Spec': encodeURIComponent(JSON.stringify(schema)) },
  });
}

export function getPreparations(session: Session, versionId: string) {
  return request<Preparations>('/datasets/' + encodeURIComponent(versionId) + '/preparations', {
    headers: sessionHeaders(session), signal: AbortSignal.timeout(15000),
  });
}

function prepare<T>(session: Session, route: string, body: object) {
  return request<T>(route, {
    method: 'POST', headers: { ...sessionHeaders(session), 'Content-Type': 'application/json' },
    signal: AbortSignal.timeout(45000), body: JSON.stringify(body),
  });
}

export function createSplit(session: Session, versionId: string, method: Method, seed: number) {
  return prepare<Split>(session, '/splits', { version_id: versionId, method, seed });
}

export function fitTransform(session: Session, versionId: string, splitId: string, imputation: Imputation, standardize: boolean) {
  return prepare<Transform>(session, '/transforms', {
    version_id: versionId, split_id: splitId, imputation, standardize,
  });
}
