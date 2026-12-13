export interface MlHardwareInfo {
  python_version: string;
  conda_env: string;
  torch_version: string | null;
  cuda_available: boolean;
  cuda_version: string | null;
  gpu_name: string | null;
  gpu_vram_gb: number | null;
}

export interface MlHealthResponse {
  status: string;
  hardware: MlHardwareInfo;
  tokenizer: {
    version: string;
    vocab_size: number;
    steps_per_beat: number;
  };
  config: {
    project_root: string;
    raw_dataset_dir: string;
    own_dataset_dir?: string;
    library_dataset_dir?: string;
    tokenized_dir: string;
    models_dir: string;
  };
}

export interface MlConfigResponse {
  project_root: string;
  raw_dataset_dir: string;
  tokenized_dir: string;
  project_root_exists: boolean;
  raw_dataset_dir_exists: boolean;
}

export interface DatasetSongWarning {
  kind: 'parse_error' | 'missing_txt' | 'empty_midi' | 'discarded' | 'suspect_track_label';
  severity: 'error' | 'warning' | 'info';
  message: string;
}

export interface DatasetSongItem {
  id: string;
  title: string;
  relative_midi_path: string;
  relative_txt_path: string | null;
  abs_midi_path: string;
  abs_txt_path: string | null;
  subfolder: string;
  has_txt: boolean;
  size_bytes: number;
  origin: string;
  file_type: string;
  work_status: string;
  triage: string;
  review_status: string;
  genre: string;
  genre_token: string;
  subgenres: string[];
  moods: string[];
  rating: number | null;
  key_display: string;
  key_token: string;
  bpm: number | null;
  tempo_token: string;
  time_signature: string;
  ppqn: number;
  track_count: number;
  active_tracks: number;
  sidecar_track_count: number;
  note_count: number;
  bar_count: number;
  duration_sec: number;
  voice_counts: Record<string, number>;
  family_counts: Record<string, number>;
  warnings: DatasetSongWarning[];
  parse_error: string | null;
}

export interface DistributionBucket {
  key: string;
  label: string;
  count: number;
}

export interface DatasetScanResponse {
  raw_dir: string;
  is_large_library?: boolean;
  sample_count?: number;
  estimated_unique_phrases?: number;
  summary: {
    total_midi: number;
    paired_with_txt: number;
    missing_txt: number;
    valid_for_training: number;
    orphaned_txt_count: number;
    total_notes: number;
    total_bars: number;
    total_duration_sec: number;
    avg_tracks_per_song: number;
    songs_with_warnings: number;
    songs_with_suspect_labels: number;
  };
  orphaned_txt: string[];
  distributions: {
    genres: DistributionBucket[];
    moods: DistributionBucket[];
    keys: DistributionBucket[];
    voices: DistributionBucket[];
    ratings: DistributionBucket[];
    triage: DistributionBucket[];
    review_status: DistributionBucket[];
  };
  songs: DatasetSongItem[];
}

export type TokenCategory =
  | 'special'
  | 'header'
  | 'structure'
  | 'time'
  | 'voice'
  | 'pitch'
  | 'drum'
  | 'velocity'
  | 'duration'
  | 'other';

export interface InspectedToken {
  token: string;
  id: number;
  category: TokenCategory;
}

export interface InspectedVoiceSummary {
  voice_token: string;
  voice_label: string;
  track_count: number;
  note_count: number;
  sample_tracks: string[];
}

export interface InspectedTrackMapping {
  track_index: number;
  track_name: string;
  note_count: number;
  source_family: string;
  source_articulation: string;
  source_role: string;
  voice_token: string;
  voice_label: string;
}

export interface InspectedBarPreview {
  bar_number: number;
  section: string | null;
  note_count: number;
  token_count: number;
  tokens: InspectedToken[];
}

export interface TokenInspectResponse {
  title: string;
  midi_path: string;
  has_txt: boolean;
  vocab_size: number;
  steps_per_beat: number;
  total_tokens: number;
  total_notes: number;
  total_bars: number;
  avg_tokens_per_bar: number;
  bpm: number | null;
  time_signature: string;
  header_tokens: InspectedToken[];
  voice_summary: InspectedVoiceSummary[];
  voice_mapping: InspectedTrackMapping[];
  bars_preview: InspectedBarPreview[];
  bars_shown: number;
}

export interface DatasetSnapshotManifest {
  name: string;
  created_at: string;
  tokenizer_version: string;
  vocab_size: number;
  raw_dir: string;
  output_dir: string;
  config: {
    scope: 'valid' | 'reviewed' | 'keep' | string;
    val_ratio: number;
    seed: number;
    require_txt: boolean;
    dedupe_mode?: 'transposition' | 'exact' | 'none' | string;
    min_notes?: number;
    min_bars?: number;
    merge_kits?: boolean;
  };
  stats: {
    source_files_scanned?: number;
    total_songs: number;
    train_songs: number;
    val_songs: number;
    total_tokens: number;
    train_tokens: number;
    val_tokens: number;
    total_notes: number;
    total_bars: number;
    avg_tokens_per_song: number;
    avg_tokens_per_bar?: number;
    disk_size_bytes: number;
    build_time_sec?: number;
    merged_kits_count?: number;
    kit_stems_merged?: number;
    kit_masters_kept?: number;
    kit_slices_skipped?: number;
    skipped_exact_dupes?: number;
    skipped_transp_dupes?: number;
    skipped_short?: number;
    skipped_errors?: number;
    genre_counts?: Record<string, number>;
    type_counts?: Record<string, number>;
    tier_counts?: Record<string, number>;
  };
  songs: Array<{
    composition_id: string;
    title: string;
    relative_midi_path: string;
    genre: string;
    type_token?: string;
    tier_token?: string;
    split: 'train' | 'val';
    token_count: number;
    bar_count: number;
    note_count: number;
  }>;
}

export interface SnapshotListResponse {
  tokenized_dir: string;
  snapshots: DatasetSnapshotManifest[];
}

export interface AsyncDatasetBuildStatus {
  is_running: boolean;
  stage: 'idle' | 'starting' | 'scanning' | 'tokenizing' | 'saving' | 'completed' | 'cancelled' | 'failed' | string;
  snapshot_name: string | null;
  processed: number;
  total_files: number;
  kept_songs: number;
  merged_kits_count?: number;
  skipped_exact_dupes: number;
  skipped_transp_dupes: number;
  skipped_short: number;
  skipped_filtered: number;
  skipped_errors: number;
  elapsed_sec: number;
  eta_sec: number | null;
  files_per_sec: number;
  message: string;
  error: string | null;
  result: DatasetSnapshotManifest | null;
}

// ---------------------------------------------------------------------------
// Training & GPU Telemetry Types (Schritt 2)
// ---------------------------------------------------------------------------

export interface GpuTelemetryResponse {
  available: boolean;
  name?: string;
  memory_used_gb?: number;
  memory_total_gb?: number;
  memory_percent?: number;
  utilization_percent?: number;
  temperature_c?: number;
  power_w?: number;
}

export interface ModelPresetInfo {
  label: string;
  description: string;
  n_layer: number;
  n_head: number;
  d_model: number;
  dropout: number;
}

export interface TrainingMetricPoint {
  step: number;
  train_loss: number | null;
  val_loss: number | null;
  lr: number;
  tokens_per_sec: number;
  epochs_seen?: number;
  timestamp: string;
}

export interface TrainingCheckpointInfo {
  kind: 'best' | 'latest' | string;
  filename: string;
  path: string;
  size_bytes: number;
  updated_at: string;
}

export interface TrainingRunConfig {
  run_name: string;
  snapshot_name: string;
  snapshot_dir: string;
  preset: 'mini' | 'small' | 'medium' | 'large' | 'xl' | string;
  n_layer: number;
  n_head: number;
  d_model: number;
  dropout: number;
  context_len: number;
  batch_size: number;
  grad_accum_steps?: number;
  pack_sequences?: boolean;
  curated_boost?: number;
  max_steps: number;
  learning_rate: number;
  transpose_range: number;
  eval_every: number;
  save_every: number;
  resume_checkpoint: string | null;
  resume_mode: 'resume' | 'finetune' | string;
  created_at?: string;
}

export interface TrainingRunStatus {
  run_name: string;
  state: 'starting' | 'running' | 'completed' | 'stopped' | 'failed' | string;
  pid?: number;
  step: number;
  total_steps: number;
  train_loss: number | null;
  val_loss: number | null;
  best_val_loss: number | null;
  lr: number;
  tokens_per_sec: number;
  real_tokens_seen?: number;
  epochs_seen?: number;
  fill_ratio_pct?: number;
  elapsed_sec: number;
  eta_sec: number | null;
  param_count: number;
  device: string;
  precision?: string;
  started_at?: string;
  updated_at?: string;
  error: string | null;
}

export interface TrainingStatusResponse {
  is_running: boolean;
  active_run_name: string | null;
  status: TrainingRunStatus | null;
  config: TrainingRunConfig | null;
  metrics: TrainingMetricPoint[];
  logs: string[];
}

export interface TrainingRunSummary {
  run_name: string;
  run_dir: string;
  is_active: boolean;
  config: TrainingRunConfig;
  status: Partial<TrainingRunStatus>;
  checkpoints: TrainingCheckpointInfo[];
}

export interface TrainingRunDetail extends TrainingRunSummary {
  metrics: TrainingMetricPoint[];
  logs: string[];
}

export interface TrainingRunsListResponse {
  models_dir: string;
  runs: TrainingRunSummary[];
}

// ---------------------------------------------------------------------------
// MIDI Generation & Evaluation Types (Schritt 3)
// ---------------------------------------------------------------------------

export type GeneratorPlayMode = 'poly' | 'melodic' | 'chords' | 'mono';
export type GeneratorDrumsMode = 'auto' | 'yes' | 'no';
export type GeneratorSeedMode = 'continue' | 'expand';

export interface GeneratedQualitySummary {
  score: number;
  bars_achieved: number;
  bars_target: number;
  active_voices: number;
  expected_voices: number;
  key_fit_pct: number | null;
  unique_gen_bars: number;
  adjacent_same_bars: number;
  unique_velocities: number;
  max_consec_same_pitch: number;
  candidates_evaluated?: number;
  candidate_scores?: number[];
}

export interface GenerationOptionItem {
  token: string;
  label: string;
}

export interface GeneratedMidiItem {
  filename: string;
  midi_path: string;
  created_at: string;
  checkpoint_path?: string;
  run_name: string;
  checkpoint_name: string;
  checkpoint_step?: number;
  checkpoint_val_loss?: number | null;
  prompt: {
    type?: string | null;
    tier?: string | null;
    genre?: string;
    moods?: string[];
    key?: string;
    tempo_bpm?: number;
    time_signature?: string;
    section?: string | null;
    voice_focus?: string | null;
    allowed_voices?: string[];
    auto_selected_voices?: string[];
    play_mode?: GeneratorPlayMode | string;
    include_drums?: GeneratorDrumsMode | string;
    seed_mode?: GeneratorSeedMode | string | null;
    min_pitch?: number;
    max_pitch?: number;
    scale_lock?: boolean;
    seed_song?: string | null;
    seed_bars?: number;
    skipped_untrained_tokens?: string[];
  };
  sampling: {
    target_bars?: number;
    temperature?: number;
    top_p?: number;
    top_k?: number;
    repetition_penalty?: number;
    num_candidates?: number;
    seed?: number | null;
  };
  quality?: GeneratedQualitySummary;
  stats: {
    generated_tokens?: number;
    bars?: number;
    total_notes?: number;
    track_count?: number;
    voices?: Array<{ name: string; note_count: number }>;
    duration_sec?: number;
    generation_time_sec?: number;
    size_bytes?: number;
  };
  header_tokens?: string[];
}

export interface UploadedSeedMidiInfo {
  filename: string;
  path: string;
  total_bars: number;
  total_notes: number;
  key_token: string;
  key_label: string;
  tempo_bpm: number | null;
  voices: string[];
}

export interface GenerateOptionsResponse {
  evaluation_dir: string;
  options: {
    types?: GenerationOptionItem[];
    tiers?: GenerationOptionItem[];
    genres: GenerationOptionItem[];
    moods: GenerationOptionItem[];
    keys: GenerationOptionItem[];
    tempos: number[];
    time_signatures: GenerationOptionItem[];
    sections: GenerationOptionItem[];
    voices: GenerationOptionItem[];
  };
  runs: TrainingRunSummary[];
  trained_tokens_by_run?: Record<string, string[]>;
  header_token_counts_by_run?: Record<string, Record<string, number>>;
  generated: GeneratedMidiItem[];
  seed_songs: Array<{ label: string; path: string }>;
}
