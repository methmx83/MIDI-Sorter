import type {
  AsyncDatasetBuildStatus,
  DatasetScanResponse,
  DatasetSnapshotManifest,
  GenerateOptionsResponse,
  GeneratedMidiItem,
  GeneratorDrumsMode,
  GeneratorPlayMode,
  GeneratorSeedMode,
  GpuTelemetryResponse,
  MlConfigResponse,
  MlHealthResponse,
  ModelPresetInfo,
  SnapshotListResponse,
  TokenInspectResponse,
  TrainingRunDetail,
  TrainingRunsListResponse,
  TrainingStatusResponse,
  UploadedSeedMidiInfo,
} from '../types/ml';

const API_BASE = '/api/ml';

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === 'string') {
        detail = body.detail;
      }
    } catch {
      // Ignore parse errors
    }
    throw new Error(detail);
  }

  return (await res.json()) as T;
}

export async function fetchMlHealth(): Promise<MlHealthResponse> {
  return apiFetch<MlHealthResponse>('/health', { cache: 'no-store' });
}

export async function fetchMlConfig(): Promise<MlConfigResponse> {
  return apiFetch<MlConfigResponse>('/config', { cache: 'no-store' });
}

export async function saveMlConfig(
  project_root: string,
  raw_dataset_dir: string
): Promise<MlConfigResponse> {
  return apiFetch<MlConfigResponse>('/config', {
    method: 'POST',
    body: JSON.stringify({ project_root, raw_dataset_dir }),
  });
}

export async function scanMlDataset(raw_dataset_dir?: string): Promise<DatasetScanResponse> {
  return apiFetch<DatasetScanResponse>('/dataset/scan', {
    method: 'POST',
    body: JSON.stringify({ raw_dataset_dir: raw_dataset_dir || null }),
  });
}

export async function inspectMlSongTokens(
  abs_midi_path: string,
  abs_txt_path: string | null,
  max_bars = 8,
  relative_path_hint?: string | null
): Promise<TokenInspectResponse> {
  return apiFetch<TokenInspectResponse>('/dataset/inspect-tokens', {
    method: 'POST',
    body: JSON.stringify({
      abs_midi_path,
      abs_txt_path,
      max_bars,
      relative_path_hint: relative_path_hint || null,
    }),
  });
}

export async function startAsyncDatasetBuild(params: {
  snapshot_name: string;
  raw_dataset_dir?: string;
  scope: 'valid' | 'reviewed' | 'keep';
  val_ratio: number;
  seed?: number;
  require_txt?: boolean;
  dedupe_mode?: 'transposition' | 'exact' | 'none';
  min_notes?: number;
  min_bars?: number;
  merge_kits?: boolean;
}): Promise<AsyncDatasetBuildStatus> {
  return apiFetch<AsyncDatasetBuildStatus>('/dataset/build-async', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function fetchDatasetBuildStatus(): Promise<AsyncDatasetBuildStatus> {
  return apiFetch<AsyncDatasetBuildStatus>('/dataset/build-status', { cache: 'no-store' });
}

export async function cancelDatasetBuild(): Promise<{ cancelling: boolean }> {
  return apiFetch<{ cancelling: boolean }>('/dataset/build-cancel', { method: 'POST' });
}

export async function buildMlDatasetSnapshot(params: {
  snapshot_name: string;
  raw_dataset_dir?: string;
  scope: 'valid' | 'reviewed' | 'keep';
  val_ratio: number;
  seed?: number;
  require_txt?: boolean;
}): Promise<DatasetSnapshotManifest> {
  return apiFetch<DatasetSnapshotManifest>('/dataset/build', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function fetchMlSnapshots(): Promise<SnapshotListResponse> {
  return apiFetch<SnapshotListResponse>('/dataset/snapshots', { cache: 'no-store' });
}

export async function deleteMlSnapshot(snapshotName: string): Promise<void> {
  await apiFetch<{ deleted: string }>(
    `/dataset/snapshots/${encodeURIComponent(snapshotName)}`,
    { method: 'DELETE' }
  );
}

// ---------------------------------------------------------------------------
// Training & GPU Endpoints (Schritt 2)
// ---------------------------------------------------------------------------

export async function fetchGpuTelemetry(): Promise<GpuTelemetryResponse> {
  return apiFetch<GpuTelemetryResponse>('/gpu', { cache: 'no-store' });
}

export async function fetchTrainingPresets(): Promise<{ presets: Record<string, ModelPresetInfo> }> {
  return apiFetch<{ presets: Record<string, ModelPresetInfo> }>('/training/presets', {
    cache: 'no-store',
  });
}

export async function fetchTrainingStatus(): Promise<TrainingStatusResponse> {
  return apiFetch<TrainingStatusResponse>('/training/status', { cache: 'no-store' });
}

export async function fetchTrainingRuns(): Promise<TrainingRunsListResponse> {
  return apiFetch<TrainingRunsListResponse>('/training/runs', { cache: 'no-store' });
}

export async function fetchTrainingRunDetail(runName: string): Promise<TrainingRunDetail> {
  return apiFetch<TrainingRunDetail>(`/training/runs/${encodeURIComponent(runName)}`, {
    cache: 'no-store',
  });
}

export async function startTrainingRun(params: {
  run_name: string;
  snapshot_name: string;
  preset: 'mini' | 'small' | 'medium' | 'large' | 'xl';
  context_len: number;
  batch_size: number;
  grad_accum_steps?: number;
  pack_sequences?: boolean;
  curated_boost?: number;
  max_steps: number;
  learning_rate: number;
  transpose_range: number;
  eval_every?: number;
  save_every?: number;
  resume_checkpoint?: string | null;
  resume_mode?: 'resume' | 'finetune';
  seed?: number;
}): Promise<{ started: boolean; run_name: string; run_dir: string; pid: number }> {
  return apiFetch('/training/start', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function stopTrainingRun(force = false): Promise<{ stopping: boolean; message: string }> {
  return apiFetch('/training/stop', {
    method: 'POST',
    body: JSON.stringify({ force }),
  });
}

export async function deleteTrainingRun(runName: string): Promise<void> {
  await apiFetch<{ deleted: string }>(`/training/runs/${encodeURIComponent(runName)}`, {
    method: 'DELETE',
  });
}

// ---------------------------------------------------------------------------
// MIDI Generation & Evaluation Endpoints (Schritt 3)
// ---------------------------------------------------------------------------

export async function fetchGenerateOptions(): Promise<GenerateOptionsResponse> {
  return apiFetch<GenerateOptionsResponse>('/generate/options', { cache: 'no-store' });
}

export async function uploadSeedMidi(
  filename: string,
  contentBase64: string
): Promise<UploadedSeedMidiInfo> {
  return apiFetch<UploadedSeedMidiInfo>('/generate/upload-seed', {
    method: 'POST',
    body: JSON.stringify({
      filename,
      content_base64: contentBase64,
    }),
  });
}

export async function generateMidiFromModel(params: {
  checkpoint_path: string;
  type_token?: string | null;
  tier_token?: string | null;
  genre_token: string;
  mood_tokens: string[];
  key_token: string;
  tempo_bpm: number;
  time_signature_token: string;
  section_token: string | null;
  voice_focus?: string | null;
  allowed_voices?: string[] | null;
  play_mode?: GeneratorPlayMode;
  include_drums?: GeneratorDrumsMode;
  seed_mode?: GeneratorSeedMode;
  num_candidates?: number;
  min_pitch?: number;
  max_pitch?: number;
  scale_lock?: boolean;
  target_bars: number;
  temperature: number;
  top_p?: number;
  top_k?: number;
  repetition_penalty?: number;
  seed?: number | null;
  seed_midi_path?: string | null;
  seed_bars?: number;
}): Promise<GeneratedMidiItem> {
  return apiFetch<GeneratedMidiItem>('/generate', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function fetchGeneratedMidiBuffer(filename: string): Promise<ArrayBuffer> {
  const res = await fetch(`${API_BASE}/generate/file/${encodeURIComponent(filename)}`, {
    cache: 'no-store',
  });
  if (!res.ok) {
    throw new Error(`MIDI konnte nicht geladen werden (HTTP ${res.status})`);
  }
  return res.arrayBuffer();
}

export async function deleteGeneratedMidiFile(filename: string): Promise<void> {
  await apiFetch<{ deleted: string }>(`/generate/file/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
}
