import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Database,
  FileWarning,
  FolderOpen,
  HardDrive,
  Info,
  Layers,
  Library,
  Music2,
  Package,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
import type {
  AsyncDatasetBuildStatus,
  DatasetScanResponse,
  DatasetSnapshotManifest,
  DatasetSongItem,
  MlHealthResponse,
  TokenCategory,
  TokenInspectResponse,
} from '../types/ml';
import {
  cancelDatasetBuild,
  deleteMlSnapshot,
  fetchDatasetBuildStatus,
  fetchMlHealth,
  fetchMlSnapshots,
  inspectMlSongTokens,
  saveMlConfig,
  scanMlDataset,
  startAsyncDatasetBuild,
} from '../utils/mlApi';

const BACKEND_START_CMD =
  'call Z:\\Coding\\miniconda3\\Scripts\\activate.bat && call conda activate MIDI-Sorter_env && uvicorn ml.server:app --host 127.0.0.1 --port 8765';

function formatNumberDe(n: number): string {
  return n.toLocaleString('de-DE');
}

function formatTotalDuration(totalSec: number): string {
  const sec = Math.max(0, Math.round(totalSec));
  const hrs = Math.floor(sec / 3600);
  const mins = Math.floor((sec % 3600) / 60);
  if (hrs > 0) return `${hrs}h ${mins}m`;
  const remSec = sec % 60;
  return `${mins}m ${remSec}s`;
}

function formatEtaShort(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return '–';
  const s = Math.round(sec);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${rem.toString().padStart(2, '0')}`;
}

function formatBytesDe(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function tokenBadgeClass(category: TokenCategory): string {
  switch (category) {
    case 'special':
      return 'bg-[#2a2f3a] border-[#434c5e] text-[#c7d0df]';
    case 'header':
      return 'bg-sky-950/70 border-sky-700/60 text-sky-200';
    case 'structure':
      return 'bg-amber-950/70 border-amber-700/60 text-amber-200 font-semibold';
    case 'time':
      return 'bg-slate-800/80 border-slate-600/60 text-slate-300';
    case 'voice':
      return 'bg-violet-950/75 border-violet-700/65 text-violet-200 font-medium';
    case 'pitch':
      return 'bg-emerald-950/70 border-emerald-700/60 text-emerald-200';
    case 'drum':
      return 'bg-rose-950/70 border-rose-700/60 text-rose-200';
    case 'velocity':
      return 'bg-cyan-950/60 border-cyan-800/50 text-cyan-200/90';
    case 'duration':
      return 'bg-indigo-950/60 border-indigo-800/50 text-indigo-200/90';
    default:
      return 'bg-[#20242c] border-[#343b48] text-[#cdd5e0]';
  }
}

const TOKEN_LEGEND: Array<{ category: TokenCategory; label: string; hint: string }> = [
  { category: 'header', label: 'Kopfzeile', hint: 'Typ, Fokus-Stufe, Genre, Mood, Tonart, Tempo, Besetzung (HAS_*)' },
  { category: 'structure', label: 'BAR / Abschnitt', hint: 'Neuer Takt oder Song-Abschnitt' },
  { category: 'time', label: 'POS', hint: 'Position im Takt (12 Schritte/Beat)' },
  { category: 'voice', label: 'VOICE', hint: 'Eine der 13 musikalischen Stimmen' },
  { category: 'pitch', label: 'PITCH', hint: 'Melodie-/Akkord-Note (transponierbar)' },
  { category: 'drum', label: 'DRUM', hint: 'Drum-/Percussion-Hit (bleibt fest)' },
  { category: 'velocity', label: 'VEL', hint: 'Anschlagstärke (1–16)' },
  { category: 'duration', label: 'DUR', hint: 'Notendauer in 1/12-Beat-Schritten' },
];

export const DatasetTab: React.FC = () => {
  const [health, setHealth] = useState<MlHealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState<boolean>(false);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(true);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  const [projectRoot, setProjectRoot] = useState<string>('X:\\AI-FINETUNING\\Auftakt-AI-MIDI');
  const [rawDatasetDir, setRawDatasetDir] = useState<string>(
    'X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\datasets\\raw\\OWN-COMPOSITIONS'
  );
  const [ownDatasetDir, setOwnDatasetDir] = useState<string>(
    'X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\datasets\\raw\\OWN-COMPOSITIONS'
  );
  const [libraryDatasetDir, setLibraryDatasetDir] = useState<string>(
    'X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\datasets\\raw\\LIBRARY-MIDI'
  );
  const [showPathSettings, setShowPathSettings] = useState<boolean>(false);

  const [scanning, setScanning] = useState<boolean>(false);
  const [scanData, setScanData] = useState<DatasetScanResponse | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);

  const [songSearch, setSongSearch] = useState<string>('');
  const [genreFilter, setGenreFilter] = useState<string>('all');
  const [onlyWarnings, setOnlyWarnings] = useState<boolean>(false);
  const [warningsExpanded, setWarningsExpanded] = useState<boolean>(false);

  const [rightPanelTab, setRightPanelTab] = useState<'inspector' | 'build'>('inspector');

  // Token-Inspektor State
  const [selectedSong, setSelectedSong] = useState<DatasetSongItem | null>(null);
  const [inspectMaxBars, setInspectMaxBars] = useState<number>(6);
  const [inspecting, setInspecting] = useState<boolean>(false);
  const [inspectData, setInspectData] = useState<TokenInspectResponse | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [showTrackMapping, setShowTrackMapping] = useState<boolean>(false);

  // Snapshot-Builder State (Multi-Core Async v2)
  const [snapshotName, setSnapshotName] = useState<string>('library_base_v2');
  const [buildScope, setBuildScope] = useState<'valid' | 'reviewed' | 'keep'>('valid');
  const [valRatioPct, setValRatioPct] = useState<number>(10);
  const [requireTxt, setRequireTxt] = useState<boolean>(false);
  const [dedupeMode, setDedupeMode] = useState<'transposition' | 'exact' | 'none'>('transposition');
  const [minNotes, setMinNotes] = useState<number>(16);
  const [minBars, setMinBars] = useState<number>(2);
  const [mergeKits, setMergeKits] = useState<boolean>(true);

  const [buildStatus, setBuildStatus] = useState<AsyncDatasetBuildStatus | null>(null);
  const [buildError, setBuildError] = useState<string | null>(null);
  const [buildSuccess, setBuildSuccess] = useState<DatasetSnapshotManifest | null>(null);
  const [snapshots, setSnapshots] = useState<DatasetSnapshotManifest[]>([]);
  const [tokenizedDir, setTokenizedDir] = useState<string>(
    'X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\datasets\\tokenized'
  );

  const wasBuildingRef = useRef<boolean>(false);

  const loadSnapshots = useCallback(async () => {
    try {
      const res = await fetchMlSnapshots();
      setSnapshots(res.snapshots);
      setTokenizedDir(res.tokenized_dir);
    } catch {
      // Ignore if backend is offline
    }
  }, []);

  const applySmartBuildDefaults = useCallback((scan: DatasetScanResponse) => {
    const isLib = Boolean(scan.is_large_library) || scan.summary.paired_with_txt === 0;
    if (isLib) {
      setSnapshotName('library_base_v2');
      setRequireTxt(false);
      setDedupeMode('transposition');
      setMinNotes(16);
      setMinBars(2);
      setMergeKits(true);
    } else {
      setSnapshotName(`own_${scan.summary.total_midi}_v2`);
      setRequireTxt(scan.summary.paired_with_txt > 0);
      setDedupeMode('exact');
      setMinNotes(4);
      setMinBars(1);
      setMergeKits(false);
    }
  }, []);

  const runScan = useCallback(
    async (targetDir?: string, updateDefaults = false) => {
      setScanning(true);
      setScanError(null);
      setGenreFilter('all');
      setSongSearch('');
      setOnlyWarnings(false);
      try {
        const res = await scanMlDataset(targetDir);
        setScanData(res);
        if (updateDefaults) {
          applySmartBuildDefaults(res);
        }
        setSelectedSong((prev) => {
          if (prev && res.songs.some((s) => s.abs_midi_path === prev.abs_midi_path)) {
            return prev;
          }
          return res.songs[0] ?? null;
        });
      } catch (err) {
        setScanError(err instanceof Error ? err.message : 'Fehler beim Scannen des Ordners.');
      } finally {
        setScanning(false);
      }
    },
    [applySmartBuildDefaults]
  );

  const connectAndInit = useCallback(async () => {
    setCheckingHealth(true);
    setScanError(null);
    try {
      const [h, bs] = await Promise.all([fetchMlHealth(), fetchDatasetBuildStatus()]);
      setHealth(h);
      setBuildStatus(bs);
      wasBuildingRef.current = bs.is_running;
      setBackendOffline(false);
      setProjectRoot(h.config.project_root);
      setRawDatasetDir(h.config.raw_dataset_dir);
      if (h.config.own_dataset_dir) setOwnDatasetDir(h.config.own_dataset_dir);
      if (h.config.library_dataset_dir) setLibraryDatasetDir(h.config.library_dataset_dir);
      setTokenizedDir(h.config.tokenized_dir);
      await Promise.all([runScan(h.config.raw_dataset_dir, true), loadSnapshots()]);
    } catch {
      setHealth(null);
      setBackendOffline(true);
    } finally {
      setCheckingHealth(false);
    }
  }, [runScan, loadSnapshots]);

  useEffect(() => {
    void connectAndInit();
  }, [connectAndInit]);

  // Live Polling während ein Multi-Core Dataset-Build läuft
  useEffect(() => {
    if (backendOffline || !buildStatus?.is_running) return;
    const id = window.setInterval(async () => {
      try {
        const st = await fetchDatasetBuildStatus();
        setBuildStatus(st);
        if (wasBuildingRef.current && !st.is_running) {
          wasBuildingRef.current = false;
          if (st.stage === 'completed' && st.result) {
            setBuildSuccess(st.result);
            setBuildError(null);
            await loadSnapshots();
          } else if (st.error) {
            setBuildError(st.error);
          }
        }
      } catch {
        // Ignore transient poll error
      }
    }, 650);
    return () => window.clearInterval(id);
  }, [backendOffline, buildStatus?.is_running, loadSnapshots]);

  // Song im Token-Inspektor laden, sobald Song oder Taktanzahl wechselt
  useEffect(() => {
    if (!selectedSong || backendOffline) return;
    let cancelled = false;
    setInspecting(true);
    setInspectError(null);
    inspectMlSongTokens(
      selectedSong.abs_midi_path,
      selectedSong.abs_txt_path,
      inspectMaxBars,
      selectedSong.relative_midi_path
    )
      .then((res) => {
        if (!cancelled) setInspectData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setInspectError(err instanceof Error ? err.message : 'Tokenisierung fehlgeschlagen.');
        }
      })
      .finally(() => {
        if (!cancelled) setInspecting(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedSong, inspectMaxBars, backendOffline]);

  const handleQuickSwitchSource = async (targetDir: string) => {
    setRawDatasetDir(targetDir);
    try {
      const saved = await saveMlConfig(projectRoot, targetDir);
      setRawDatasetDir(saved.raw_dataset_dir);
      setTokenizedDir(saved.tokenized_dir);
      await runScan(saved.raw_dataset_dir, true);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Wechsel fehlgeschlagen.');
    }
  };

  const handleSavePathsAndScan = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const saved = await saveMlConfig(projectRoot, rawDatasetDir);
      setProjectRoot(saved.project_root);
      setRawDatasetDir(saved.raw_dataset_dir);
      setTokenizedDir(saved.tokenized_dir);
      await Promise.all([runScan(saved.raw_dataset_dir, true), loadSnapshots()]);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Pfad konnte nicht gespeichert werden.');
    }
  };

  const handleBuildSnapshot = async (e: React.FormEvent) => {
    e.preventDefault();
    setBuildError(null);
    setBuildSuccess(null);
    try {
      const st = await startAsyncDatasetBuild({
        snapshot_name: snapshotName,
        raw_dataset_dir: rawDatasetDir,
        scope: buildScope,
        val_ratio: valRatioPct / 100,
        require_txt: requireTxt,
        dedupe_mode: dedupeMode,
        min_notes: minNotes,
        min_bars: minBars,
        merge_kits: mergeKits,
      });
      wasBuildingRef.current = true;
      setBuildStatus(st);
    } catch (err) {
      setBuildError(err instanceof Error ? err.message : 'Snapshot-Bau konnte nicht gestartet werden.');
    }
  };

  const handleCancelBuild = async () => {
    try {
      await cancelDatasetBuild();
    } catch {
      // Ignore
    }
  };

  const handleDeleteSnapshot = async (name: string) => {
    try {
      await deleteMlSnapshot(name);
      if (buildSuccess?.name === name) setBuildSuccess(null);
      await loadSnapshots();
    } catch (err) {
      setBuildError(err instanceof Error ? err.message : 'Löschen fehlgeschlagen.');
    }
  };

  const handleCopyCmd = async () => {
    try {
      await navigator.clipboard.writeText(BACKEND_START_CMD);
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      // Ignore
    }
  };

  const isOwnActive = rawDatasetDir.trim().toLowerCase() === ownDatasetDir.trim().toLowerCase();
  const isLibraryActive =
    rawDatasetDir.trim().toLowerCase() === libraryDatasetDir.trim().toLowerCase();
  const isBuilding = Boolean(buildStatus?.is_running);

  const filteredSongs = useMemo(() => {
    if (!scanData) return [];
    const q = songSearch.trim().toLowerCase();
    return scanData.songs.filter((s) => {
      if (genreFilter !== 'all' && s.genre !== genreFilter) return false;
      if (onlyWarnings && s.warnings.length === 0) return false;
      if (!q) return true;
      return (
        s.title.toLowerCase().includes(q) ||
        s.relative_midi_path.toLowerCase().includes(q) ||
        s.genre.toLowerCase().includes(q) ||
        s.key_display.toLowerCase().includes(q) ||
        s.moods.some((m) => m.toLowerCase().includes(q))
      );
    });
  }, [scanData, songSearch, genreFilter, onlyWarnings]);

  const buildProgressPct =
    buildStatus && buildStatus.total_files > 0
      ? Math.min(100, Math.round((buildStatus.processed / buildStatus.total_files) * 100))
      : 0;

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-[#16181c] overflow-hidden">
      {/* Top Dataset Bar with 1-Click Own / Library Switcher */}
      <div className="px-4 py-2.5 bg-[#191c22] border-b border-[#292f38] flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0 flex-wrap">
          {checkingHealth ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-[#222730] border border-[#323a47] text-[#98a3b3]">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#5eb1e6]" />
              Verbinde mit ML-Backend…
            </span>
          ) : backendOffline ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-amber-950/50 border border-amber-700/60 text-amber-200">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              ML-Backend offline (Port 8765)
            </span>
          ) : (
            <span className="inline-flex items-center gap-2 px-2.5 py-1 rounded text-xs bg-emerald-950/40 border border-emerald-700/50 text-emerald-200">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              <span>
                {health?.hardware.gpu_name
                  ? `${health.hardware.gpu_name} (${health.hardware.gpu_vram_gb} GB)`
                  : `Python ${health?.hardware.python_version}`}
              </span>
            </span>
          )}

          {/* 1-Klick Quell-Umschalter: OWN vs. LIBRARY */}
          {!backendOffline && (
            <div className="inline-flex items-center p-0.5 rounded-md bg-[#111419] border border-[#2b323f]">
              <button
                type="button"
                disabled={scanning || isBuilding}
                onClick={() => void handleQuickSwitchSource(ownDatasetDir)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition-colors disabled:opacity-50 ${
                  isOwnActive
                    ? 'bg-[#25364a] text-white shadow-sm'
                    : 'text-[#8e98a7] hover:text-white'
                }`}
              >
                <Music2 className="w-3.5 h-3.5 text-[#5eb1e6]" />
                Eigene (OWN)
              </button>
              <button
                type="button"
                disabled={scanning || isBuilding}
                onClick={() => void handleQuickSwitchSource(libraryDatasetDir)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition-colors disabled:opacity-50 ${
                  isLibraryActive
                    ? 'bg-[#25364a] text-white shadow-sm'
                    : 'text-[#8e98a7] hover:text-white'
                }`}
              >
                <Library className="w-3.5 h-3.5 text-violet-400" />
                Library (LIBRARY-MIDI)
              </button>
            </div>
          )}

          {!backendOffline && (
            <button
              type="button"
              onClick={() => setShowPathSettings((v) => !v)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-[#20252d] hover:bg-[#272e38] border border-[#313946] text-[#c7d0dd] transition-colors max-w-[340px]"
              title="Ordnerpfade manuell anpassen"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[#5eb1e6] shrink-0" />
              <span className="truncate font-mono text-[11px]">{rawDatasetDir}</span>
              {showPathSettings ? (
                <ChevronDown className="w-3.5 h-3.5 text-[#7f8a99] shrink-0" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5 text-[#7f8a99] shrink-0" />
              )}
            </button>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={scanning}
            onClick={() =>
              backendOffline ? void connectAndInit() : void runScan(rawDatasetDir, false)
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-[#253241] hover:bg-[#2e3f52] border border-[#4ea1d3]/60 text-[#dceeff] disabled:opacity-50 transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${scanning ? 'animate-spin' : ''}`} />
            {backendOffline ? 'Erneut verbinden' : scanning ? 'Scanne…' : 'Neu scannen'}
          </button>
        </div>
      </div>

      {/* Collapsible Path Settings */}
      {showPathSettings && !backendOffline && (
        <form
          onSubmit={handleSavePathsAndScan}
          className="px-4 py-3 bg-[#15181e] border-b border-[#292f38] grid grid-cols-1 lg:grid-cols-[1fr_1fr_auto] gap-3 items-end text-xs shrink-0"
        >
          <label className="space-y-1 block">
            <span className="text-[#9aa4b3] font-medium">MIDI-Rohdaten-Ordner</span>
            <input
              type="text"
              value={rawDatasetDir}
              onChange={(e) => setRawDatasetDir(e.target.value)}
              className="w-full px-2.5 py-1.5 rounded bg-[#101318] border border-[#2f3744] font-mono text-[#e3eaf3] focus:outline-none focus:border-[#4ea1d3]"
            />
          </label>
          <label className="space-y-1 block">
            <span className="text-[#9aa4b3] font-medium">
              Projekt-Workspace (speichert Snapshots in <code>datasets\tokenized\</code>)
            </span>
            <input
              type="text"
              value={projectRoot}
              onChange={(e) => setProjectRoot(e.target.value)}
              className="w-full px-2.5 py-1.5 rounded bg-[#101318] border border-[#2f3744] font-mono text-[#e3eaf3] focus:outline-none focus:border-[#4ea1d3]"
            />
          </label>
          <button
            type="submit"
            disabled={scanning}
            className="px-3.5 py-1.5 rounded font-medium bg-[#3675a3] hover:bg-[#4187ba] text-white transition-colors whitespace-nowrap"
          >
            Übernehmen &amp; Scannen
          </button>
        </form>
      )}

      {/* Offline State */}
      {backendOffline ? (
        <div className="flex-1 flex items-center justify-center p-6 overflow-y-auto">
          <div className="w-full max-w-2xl rounded-lg bg-[#1c2026] border border-[#2e3541] p-6 space-y-4">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-lg bg-amber-950/60 border border-amber-700/50 flex items-center justify-center shrink-0">
                <Terminal className="w-5 h-5 text-amber-400" />
              </div>
              <div className="space-y-1">
                <h2 className="text-base font-semibold text-white">
                  Lokales Python ML-Backend ist noch nicht gestartet
                </h2>
                <p className="text-xs text-[#98a2b0] leading-relaxed">
                  Starte <code>START-MIDI-SORTER.cmd</code>, damit das Backend auf Port 8765 läuft.
                </p>
              </div>
            </div>

            <div className="p-3.5 rounded bg-[#12151a] border border-[#2a313d] space-y-2">
              <div className="flex items-center justify-between text-[11px] text-[#8b95a4]">
                <span>Startbefehl:</span>
                <button
                  type="button"
                  onClick={handleCopyCmd}
                  className="inline-flex items-center gap-1 text-[#7cc4f0] hover:underline"
                >
                  {copiedCmd ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                  {copiedCmd ? 'Kopiert' : 'Befehl kopieren'}
                </button>
              </div>
              <pre className="text-[11.5px] font-mono text-[#d8e5f5] whitespace-pre-wrap break-all select-all">
                {BACKEND_START_CMD}
              </pre>
            </div>

            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => void connectAndInit()}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded text-xs font-medium bg-[#3675a3] hover:bg-[#4187ba] text-white transition-colors"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Jetzt verbinden
              </button>
            </div>
          </div>
        </div>
      ) : (
        /* Main 2-Column Workspace */
        <div className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-hidden">
          {/* LEFT COLUMN: Overview, Distributions, Warnings & Song/Sample Table */}
          <section className="flex-1 flex flex-col min-w-0 min-h-0 overflow-y-auto p-4 space-y-4">
            {scanError && (
              <div className="p-3 rounded bg-rose-950/40 border border-rose-700/50 text-xs text-rose-200 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>{scanError}</span>
              </div>
            )}

            {/* 4 KPI Cards */}
            {scanData && (
              <div className="grid grid-cols-2 xl:grid-cols-4 gap-3">
                <div className="p-3 rounded-lg bg-[#1c2026] border border-[#2a303b]">
                  <div className="text-[11px] text-[#8b95a4]">MIDI-Dateien</div>
                  <div className="text-xl font-semibold text-white tabular-nums mt-0.5">
                    {formatNumberDe(scanData.summary.total_midi)}
                  </div>
                  <div className="text-[11px] text-[#7c8797] mt-0.5">
                    {scanData.is_large_library
                      ? `ca. ${formatNumberDe(scanData.estimated_unique_phrases ?? 0)} einzigartige Phrasen`
                      : `${scanData.summary.paired_with_txt} mit .txt · ${scanData.summary.valid_for_training} nutzbar`}
                  </div>
                </div>

                <div className="p-3 rounded-lg bg-[#1c2026] border border-[#2a303b]">
                  <div className="text-[11px] text-[#8b95a4]">
                    {scanData.is_large_library ? 'Noten (geschätzt)' : 'Noten & Spuren'}
                  </div>
                  <div className="text-xl font-semibold text-white tabular-nums mt-0.5">
                    {formatNumberDe(scanData.summary.total_notes)}
                  </div>
                  <div className="text-[11px] text-[#7c8797] mt-0.5">
                    Ø {scanData.summary.avg_tracks_per_song} aktive Spuren / Datei
                  </div>
                </div>

                <div className="p-3 rounded-lg bg-[#1c2026] border border-[#2a303b]">
                  <div className="text-[11px] text-[#8b95a4]">
                    {scanData.is_large_library ? 'Takte (geschätzt)' : 'Takte & Spielzeit'}
                  </div>
                  <div className="text-xl font-semibold text-white tabular-nums mt-0.5">
                    {formatNumberDe(scanData.summary.total_bars)}
                  </div>
                  <div className="text-[11px] text-[#7c8797] mt-0.5">
                    Dauer {formatTotalDuration(scanData.summary.total_duration_sec)}
                  </div>
                </div>

                <div className="p-3 rounded-lg bg-[#1c2026] border border-[#2a303b]">
                  <div className="text-[11px] text-[#8b95a4]">
                    {scanData.is_large_library ? 'Modus' : 'Daten-Check'}
                  </div>
                  <div className="text-xl font-semibold tabular-nums mt-0.5 flex items-center gap-2">
                    {scanData.is_large_library ? (
                      <span className="text-violet-300 text-base">Library Auto</span>
                    ) : (
                      <>
                        <span
                          className={
                            scanData.summary.orphaned_txt_count > 0 ||
                            scanData.summary.missing_txt > 0
                              ? 'text-amber-300'
                              : 'text-emerald-300'
                          }
                        >
                          {scanData.summary.orphaned_txt_count + scanData.summary.missing_txt}
                        </span>
                        <span className="text-xs font-normal text-[#8b95a4]">Hinweise</span>
                      </>
                    )}
                  </div>
                  <div className="text-[11px] text-[#7c8797] mt-0.5">
                    {scanData.is_large_library
                      ? 'Multi-Core + Tonart-Dedupe'
                      : `${scanData.summary.songs_with_suspect_labels}× Spur-Label-Tipp`}
                  </div>
                </div>
              </div>
            )}

            {/* Large Library Info Banner */}
            {scanData?.is_large_library && (
              <div className="p-3.5 rounded-lg bg-[#151b26] border border-violet-700/45 text-xs text-[#c7d4ea] flex items-start gap-2.5">
                <Library className="w-4 h-4 text-violet-400 shrink-0 mt-0.5" />
                <div className="space-y-1 leading-relaxed">
                  <div className="font-semibold text-white">
                    Große Library erkannt ({formatNumberDe(scanData.summary.total_midi)} MIDIs ·
                    ca. {formatNumberDe(scanData.estimated_unique_phrases ?? 0)} einzigartige
                    Basis-Phrasen)
                  </div>
                  <p className="text-[#9cb0cc]">
                    Viele Orchester-Phrasen liegen in allen 24 Tonarten vor. Im Tab rechts{' '}
                    <strong>„Dataset bauen &amp; Snapshots“</strong> erkennt der Multi-Core-Builder
                    automatisch Genre, Stimme (Kurz/Lang), Tonart &amp; Tempo und entfernt redundante
                    Tonart-Duplikate in unter 1 Minute. Unten siehst du{' '}
                    <strong>{scanData.sample_count} Stichproben</strong> aus allen Ordnern zum
                    Testen im Token-Inspektor.
                  </p>
                </div>
              </div>
            )}

            {/* Data Quality Hints Banner (only for curated non-library folders) */}
            {scanData &&
              !scanData.is_large_library &&
              (scanData.orphaned_txt.length > 0 ||
                scanData.summary.missing_txt > 0 ||
                scanData.summary.songs_with_suspect_labels > 0) && (
                <div className="rounded-lg bg-[#1d1c17] border border-amber-800/40 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setWarningsExpanded((v) => !v)}
                    className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 text-left hover:bg-[#23211a] transition-colors"
                  >
                    <div className="flex items-center gap-2 text-xs text-amber-200 min-w-0">
                      <FileWarning className="w-4 h-4 text-amber-400 shrink-0" />
                      <span className="font-medium truncate">
                        Qualitäts-Check: {scanData.orphaned_txt.length} verwaiste .txt ·{' '}
                        {scanData.summary.missing_txt} MIDI ohne .txt ·{' '}
                        {scanData.summary.songs_with_suspect_labels} Songs mit Piano-Fallback-Spuren
                      </span>
                    </div>
                    {warningsExpanded ? (
                      <ChevronDown className="w-4 h-4 text-amber-300 shrink-0" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-amber-300 shrink-0" />
                    )}
                  </button>
                  {warningsExpanded && (
                    <div className="px-3.5 pb-3 pt-1 border-t border-amber-900/30 space-y-2 text-xs text-[#cbbd9f]">
                      {scanData.orphaned_txt.length > 0 && (
                        <div>
                          <div className="font-medium text-amber-200 mb-1">
                            .txt-Dateien ohne passende .mid-Datei (werden ignoriert):
                          </div>
                          <div className="flex flex-wrap gap-1.5">
                            {scanData.orphaned_txt.map((p) => (
                              <span
                                key={p}
                                className="px-2 py-0.5 rounded bg-[#14130f] border border-amber-900/50 font-mono text-[11px]"
                              >
                                {p}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                      {scanData.summary.songs_with_suspect_labels > 0 && (
                        <div className="text-[11.5px] text-[#b8aa8d]">
                          Einzelne Spuren stehen noch auf <code>Acoustic Grand Piano</code> — kein
                          Blocker, bei Bedarf über den Filter „Nur mit Hinweisen“ prüfbar.
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

            {/* Compact Distributions */}
            {scanData && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="p-3.5 rounded-lg bg-[#1c2026] border border-[#2a303b] space-y-2">
                  <div className="text-xs font-semibold text-[#dce4ef] flex items-center justify-between">
                    <span>{scanData.is_large_library ? 'Hauptordner (Dateien)' : 'Genres (Songs)'}</span>
                    <span className="text-[11px] font-normal text-[#7f8a99]">
                      {scanData.distributions.genres.length} Kategorien
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {scanData.distributions.genres.slice(0, 6).map((item) => {
                      const pct = Math.max(
                        4,
                        Math.round((item.count / Math.max(1, scanData.summary.total_midi)) * 100)
                      );
                      return (
                        <div key={item.key} className="space-y-0.5">
                          <div className="flex justify-between text-[11.5px]">
                            <span className="text-[#cfd7e3] truncate">{item.label}</span>
                            <span className="font-mono text-[#8eb8d9] tabular-nums">
                              {formatNumberDe(item.count)}
                            </span>
                          </div>
                          <div className="h-1.5 rounded-full bg-[#13161b] overflow-hidden">
                            <div
                              className="h-full rounded-full bg-[#4a9cd4]"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="p-3.5 rounded-lg bg-[#1c2026] border border-[#2a303b] space-y-2">
                  <div className="text-xs font-semibold text-[#dce4ef] flex items-center justify-between">
                    <span>
                      {scanData.is_large_library
                        ? 'Größte Unterordner'
                        : 'Stimmen-Verteilung (Spuren)'}
                    </span>
                    <span className="text-[11px] font-normal text-[#7f8a99]">
                      {scanData.is_large_library ? 'Top 6 Ordner' : '13 kanonische Stimmen'}
                    </span>
                  </div>
                  <div className="space-y-1.5">
                    {scanData.distributions.voices.slice(0, 6).map((item) => {
                      const maxV = scanData.distributions.voices[0]?.count || 1;
                      const pct = Math.max(4, Math.round((item.count / maxV) * 100));
                      return (
                        <div key={item.key} className="space-y-0.5">
                          <div className="flex justify-between text-[11.5px] gap-2">
                            <span className="text-[#cfd7e3] truncate">{item.label}</span>
                            <span className="font-mono text-violet-300 tabular-nums shrink-0">
                              {formatNumberDe(item.count)}
                            </span>
                          </div>
                          <div className="h-1.5 rounded-full bg-[#13161b] overflow-hidden">
                            <div
                              className="h-full rounded-full bg-violet-500/80"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* Song / Sample Table */}
            <div className="rounded-lg bg-[#1c2026] border border-[#2a303b] flex flex-col overflow-hidden">
              <div className="px-3.5 py-2.5 bg-[#181c22] border-b border-[#292f38] flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[#e2e8f0] flex items-center gap-2">
                  <Database className="w-3.5 h-3.5 text-[#5eb1e6]" />
                  <span>
                    {scanData?.is_large_library
                      ? `Stichproben (${filteredSongs.length} von ${formatNumberDe(
                          scanData.summary.total_midi
                        )})`
                      : `Songs (${filteredSongs.length})`}
                  </span>
                  <span className="text-[11px] font-normal text-[#7f8a99]">
                    · Klicke eine Datei an, um rechts die Auto-Tokens zu prüfen
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 text-[#758090] absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={songSearch}
                      onChange={(e) => setSongSearch(e.target.value)}
                      placeholder="Suchen…"
                      className="pl-7 pr-2.5 py-1 text-xs rounded bg-[#12151a] border border-[#2c3340] text-[#e2e7ef] placeholder:text-[#657080] focus:outline-none focus:border-[#4ea1d3] w-40"
                    />
                  </div>

                  {scanData && !scanData.is_large_library && (
                    <label className="inline-flex items-center gap-1.5 text-[11.5px] text-[#9ea8b8] cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={onlyWarnings}
                        onChange={(e) => setOnlyWarnings(e.target.checked)}
                        className="accent-[#5eb1e6] rounded"
                      />
                      Nur mit Hinweisen
                    </label>
                  )}
                </div>
              </div>

              <div className="overflow-x-auto max-h-[380px] overflow-y-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead className="sticky top-0 bg-[#171b20] text-[#8a94a4] text-[11px] border-b border-[#292f38]">
                    <tr>
                      <th className="px-3 py-2 font-medium">Titel / Pfad</th>
                      <th className="px-2.5 py-2 font-medium">Genre</th>
                      <th className="px-2.5 py-2 font-medium">Tonart</th>
                      <th className="px-2.5 py-2 font-medium text-right">BPM</th>
                      <th className="px-2.5 py-2 font-medium text-right">Spuren</th>
                      <th className="px-2.5 py-2 font-medium text-right">Noten</th>
                      <th className="px-2.5 py-2 font-medium">Quelle</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#252b34]">
                    {filteredSongs.map((song) => {
                      const isSel = selectedSong?.abs_midi_path === song.abs_midi_path;
                      return (
                        <tr
                          key={song.abs_midi_path}
                          onClick={() => {
                            setSelectedSong(song);
                            setRightPanelTab('inspector');
                          }}
                          className={`cursor-pointer transition-colors ${
                            isSel
                              ? 'bg-[#213142] text-white'
                              : 'hover:bg-[#222730] text-[#cfd7e3]'
                          }`}
                        >
                          <td className="px-3 py-2 font-medium max-w-[240px]">
                            <div className="truncate">{song.title}</div>
                            <div className="text-[10.5px] text-[#7a8596] truncate font-mono">
                              {song.relative_midi_path}
                            </div>
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap text-[#b8c4d4]">
                            {song.genre}
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap font-mono text-[11px] text-[#a7c7e2]">
                            {song.key_display}
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap text-right font-mono tabular-nums text-[#b8c4d4]">
                            {song.bpm ?? '–'}
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap text-right font-mono tabular-nums text-[#b8c4d4]">
                            {song.active_tracks}
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap text-right font-mono tabular-nums text-[#b8c4d4]">
                            {formatNumberDe(song.note_count)}
                          </td>
                          <td className="px-2.5 py-2 whitespace-nowrap">
                            {song.has_txt ? (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-emerald-950/60 border border-emerald-700/50 text-emerald-300">
                                .txt
                              </span>
                            ) : (
                              <span className="px-1.5 py-0.5 rounded text-[10px] bg-violet-950/60 border border-violet-700/50 text-violet-200">
                                Auto
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                    {!scanning && filteredSongs.length === 0 && (
                      <tr>
                        <td colSpan={7} className="px-4 py-8 text-center text-[#7d8898]">
                          Keine passenden MIDI-Dateien gefunden.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* RIGHT COLUMN: Token-Inspektor & Multi-Core Snapshot-Builder */}
          <aside className="w-full lg:w-[46%] xl:w-[44%] min-w-[340px] flex flex-col min-h-0 bg-[#181b21] border-t lg:border-t-0 lg:border-l border-[#292f38]">
            {/* Right Sub-Tabs */}
            <div className="px-4 pt-2.5 bg-[#15181e] border-b border-[#292f38] flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setRightPanelTab('inspector')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-t text-xs font-medium border-b-2 transition-colors ${
                  rightPanelTab === 'inspector'
                    ? 'border-[#5eb1e6] text-white bg-[#181b21]'
                    : 'border-transparent text-[#8d97a6] hover:text-[#dce4ef]'
                }`}
              >
                <BookOpen className="w-3.5 h-3.5" />
                Token-Inspektor (Lernen)
              </button>
              <button
                type="button"
                onClick={() => setRightPanelTab('build')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-t text-xs font-medium border-b-2 transition-colors ${
                  rightPanelTab === 'build'
                    ? 'border-[#5eb1e6] text-white bg-[#181b21]'
                    : 'border-transparent text-[#8d97a6] hover:text-[#dce4ef]'
                }`}
              >
                <Package className="w-3.5 h-3.5" />
                Dataset bauen &amp; Snapshots ({snapshots.length})
                {isBuilding && <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />}
              </button>
            </div>

            {rightPanelTab === 'inspector' ? (
              <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
                <div className="p-3 rounded-lg bg-[#141a22] border border-[#28384a] text-[#b9cde2] flex items-start gap-2.5">
                  <Info className="w-4 h-4 text-[#5eb1e6] shrink-0 mt-0.5" />
                  <p className="leading-relaxed">
                    Klicke links eine beliebige Datei an — auch bei Library-MIDIs ohne{' '}
                    <code>.txt</code> siehst du hier sofort, wie Genre, Tonart (Dateiname oder
                    Krumhansl), Stimme (Kurz/Lang) und Takte automatisch in Tokens übersetzt werden.
                  </p>
                </div>

                {inspectError && (
                  <div className="p-3 rounded bg-rose-950/40 border border-rose-700/50 text-rose-200">
                    {inspectError}
                  </div>
                )}

                {inspecting && !inspectData && (
                  <div className="py-12 text-center text-[#8a94a4] flex items-center justify-center gap-2">
                    <RefreshCw className="w-4 h-4 animate-spin text-[#5eb1e6]" />
                    Tokenisiere Datei…
                  </div>
                )}

                {inspectData && (
                  <>
                    <div className="p-3 rounded-lg bg-[#1d2128] border border-[#2c3340] space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <div className="font-semibold text-sm text-white truncate">
                          {inspectData.title}
                        </div>
                        {inspecting && (
                          <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#5eb1e6] shrink-0" />
                        )}
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                        <div className="p-2 rounded bg-[#14181e] border border-[#252c37]">
                          <div className="text-[#7f8a99]">Gesamt-Tokens</div>
                          <div className="font-mono text-white font-semibold tabular-nums">
                            {formatNumberDe(inspectData.total_tokens)}
                          </div>
                        </div>
                        <div className="p-2 rounded bg-[#14181e] border border-[#252c37]">
                          <div className="text-[#7f8a99]">Ø Tokens / Takt</div>
                          <div className="font-mono text-white font-semibold tabular-nums">
                            {inspectData.avg_tokens_per_bar}
                          </div>
                        </div>
                        <div className="p-2 rounded bg-[#14181e] border border-[#252c37]">
                          <div className="text-[#7f8a99]">Aktive Takte</div>
                          <div className="font-mono text-white font-semibold tabular-nums">
                            {inspectData.total_bars}
                          </div>
                        </div>
                        <div className="p-2 rounded bg-[#14181e] border border-[#252c37]">
                          <div className="text-[#7f8a99]">Vokabular</div>
                          <div className="font-mono text-[#7cc4f0] font-semibold tabular-nums">
                            {inspectData.vocab_size} Wörter
                          </div>
                        </div>
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="font-semibold text-[#dce4ef]">
                        1. Bedingungs-Kopfzeile (Prompt-Tokens)
                      </div>
                      <div className="p-2.5 rounded-lg bg-[#13161b] border border-[#282f3b] flex flex-wrap gap-1.5">
                        {inspectData.header_tokens.map((ht, idx) => (
                          <span
                            key={`${ht.token}-${idx}`}
                            title={`Token-ID: ${ht.id}`}
                            className={`px-2 py-0.5 rounded border font-mono text-[11px] ${tokenBadgeClass(
                              ht.category
                            )}`}
                          >
                            {ht.token}
                          </span>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-[#dce4ef] flex items-center gap-1.5">
                          <Layers className="w-3.5 h-3.5 text-violet-400" />
                          2. Spuren-Bündelung ({inspectData.voice_mapping.length} Spuren →{' '}
                          {inspectData.voice_summary.length} Stimmen)
                        </span>
                        <button
                          type="button"
                          onClick={() => setShowTrackMapping((v) => !v)}
                          className="text-[11px] text-[#7cc4f0] hover:underline"
                        >
                          {showTrackMapping ? 'Einzelspuren ausblenden' : 'Alle Spuren zeigen'}
                        </button>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                        {inspectData.voice_summary.map((vs) => (
                          <div
                            key={vs.voice_token}
                            className="p-2 rounded bg-[#14181f] border border-[#262d38] space-y-0.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-[11px] text-violet-200 truncate">
                                {vs.voice_token}
                              </span>
                              <span className="text-[10.5px] font-mono text-[#8d98a8] shrink-0">
                                {vs.track_count} Sp. · {formatNumberDe(vs.note_count)} N.
                              </span>
                            </div>
                            <div className="text-[10.5px] text-[#7c8797] truncate">
                              {vs.sample_tracks.join(', ')}
                            </div>
                          </div>
                        ))}
                      </div>

                      {showTrackMapping && (
                        <div className="max-h-48 overflow-y-auto rounded border border-[#282f3b] bg-[#12151a] divide-y divide-[#202630] text-[11px]">
                          {inspectData.voice_mapping.map((tm) => (
                            <div
                              key={tm.track_index}
                              className="px-2.5 py-1.5 flex items-center justify-between gap-2"
                            >
                              <div className="min-w-0">
                                <span className="text-[#dce4ef] font-medium">{tm.track_name}</span>
                                <span className="text-[#788394] ml-1.5">
                                  ({tm.source_family} · {tm.source_articulation})
                                </span>
                              </div>
                              <span className="font-mono text-[10.5px] text-violet-300 shrink-0">
                                → {tm.voice_token}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-[#dce4ef]">
                          3. Takt-für-Takt Token-Strom (Vorschau)
                        </span>
                        <div className="flex items-center gap-1">
                          {[4, 6, 12].map((n) => (
                            <button
                              key={n}
                              type="button"
                              onClick={() => setInspectMaxBars(n)}
                              className={`px-2 py-0.5 rounded text-[11px] border transition-colors ${
                                inspectMaxBars === n
                                  ? 'bg-[#213447] border-[#5eb1e6]/70 text-white'
                                  : 'bg-[#14181e] border-[#2b323e] text-[#8d97a6] hover:text-white'
                              }`}
                            >
                              {n} Takte
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="flex flex-wrap gap-1.5">
                        {TOKEN_LEGEND.map((item) => (
                          <span
                            key={item.label}
                            title={item.hint}
                            className={`px-1.5 py-0.5 rounded border text-[10px] ${tokenBadgeClass(
                              item.category
                            )}`}
                          >
                            {item.label}
                          </span>
                        ))}
                      </div>

                      <div className="space-y-2">
                        {inspectData.bars_preview.map((bar) => (
                          <div
                            key={bar.bar_number}
                            className="rounded-lg bg-[#12151a] border border-[#272e3a] overflow-hidden"
                          >
                            <div className="px-2.5 py-1.5 bg-[#171b22] border-b border-[#242b36] flex items-center justify-between text-[11px]">
                              <div className="flex items-center gap-2">
                                <span className="font-semibold text-amber-200">
                                  Takt {bar.bar_number}
                                </span>
                                {bar.section && (
                                  <span className="px-1.5 py-0.5 rounded bg-amber-950/70 border border-amber-700/60 font-mono text-[10px] text-amber-200">
                                    {bar.section}
                                  </span>
                                )}
                              </div>
                              <span className="font-mono text-[#828d9e]">
                                {bar.note_count} Noten · {bar.token_count} Tokens
                              </span>
                            </div>
                            <div className="p-2 flex flex-wrap gap-1 max-h-40 overflow-y-auto">
                              {bar.tokens.slice(0, 120).map((t, idx) => (
                                <span
                                  key={`${bar.bar_number}-${idx}`}
                                  title={`${t.token} (ID ${t.id})`}
                                  className={`px-1.5 py-0.5 rounded border font-mono text-[10.5px] leading-tight ${tokenBadgeClass(
                                    t.category
                                  )}`}
                                >
                                  {t.token}
                                </span>
                              ))}
                              {bar.tokens.length > 120 && (
                                <span className="px-2 py-0.5 text-[10.5px] text-[#7e8999] italic">
                                  … +{bar.tokens.length - 120} weitere Tokens
                                </span>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </>
                )}
              </div>
            ) : (
              /* SUB-TAB B: Multi-Core Dataset Builder & Saved Snapshots */
              <div className="flex-1 overflow-y-auto p-4 space-y-5 text-xs">
                <form
                  onSubmit={handleBuildSnapshot}
                  className="p-4 rounded-lg bg-[#1d2128] border border-[#2d3441] space-y-4"
                >
                  <div className="flex items-start gap-2.5">
                    <Sparkles className="w-4 h-4 text-[#5eb1e6] shrink-0 mt-0.5" />
                    <div>
                      <h3 className="text-sm font-semibold text-white">
                        Multi-Core Trainings-Snapshot bauen
                      </h3>
                      <p className="text-[11.5px] text-[#8d97a6] mt-0.5">
                        Verarbeitet auf allen CPU-Kernen sowohl deine 47 eigenen Tracks als auch
                        38.000+ Library-MIDIs inkl. automatischer Deduplizierung.
                      </p>
                    </div>
                  </div>

                  {/* 1. Snapshot Name */}
                  <label className="space-y-1 block">
                    <span className="text-[#cfd7e3] font-medium">1. Snapshot-Name</span>
                    <input
                      type="text"
                      disabled={isBuilding}
                      value={snapshotName}
                      onChange={(e) => setSnapshotName(e.target.value)}
                      placeholder="z. B. library_base_v1"
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    />
                    <span className="text-[10.5px] text-[#7d8898] block font-mono truncate">
                      Ziel: {tokenizedDir}\{snapshotName || '...'}
                    </span>
                  </label>

                  {/* 2. Deduplication Mode */}
                  <div className="space-y-1.5">
                    <span className="text-[#cfd7e3] font-medium block">
                      2. Intelligente Deduplizierung
                    </span>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                      {(
                        [
                          {
                            id: 'transposition',
                            label: 'Exakt + Tonart-Kopien',
                            hint: 'Empfohlen für Library (behält 1× Dur + 1× Moll)',
                          },
                          {
                            id: 'exact',
                            label: 'Nur exakte Kopien',
                            hint: 'Behält verschiedene Tonarten',
                          },
                          {
                            id: 'none',
                            label: 'Aus',
                            hint: 'Alle Dateien behalten',
                          },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          disabled={isBuilding}
                          onClick={() => setDedupeMode(opt.id)}
                          className={`p-2 rounded border text-left transition-colors disabled:opacity-50 ${
                            dedupeMode === opt.id
                              ? 'bg-[#213345] border-[#5eb1e6]/80 text-white'
                              : 'bg-[#14181e] border-[#2a323e] text-[#98a2b2] hover:border-[#3b4657]'
                          }`}
                        >
                          <div className="font-semibold text-[11px]">{opt.label}</div>
                          <div className="text-[10px] text-[#7f8a9a] mt-0.5">{opt.hint}</div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* 3. Min Notes, Min Bars & Auto Kit-Merging */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-start">
                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-1 block">
                        <span className="text-[#cfd7e3] font-medium">Min. Noten</span>
                        <input
                          type="number"
                          min={1}
                          max={500}
                          disabled={isBuilding}
                          value={minNotes}
                          onChange={(e) => setMinNotes(Math.max(1, Number(e.target.value) || 16))}
                          className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] disabled:opacity-50"
                        />
                      </label>
                      <label className="space-y-1 block">
                        <span className="text-[#cfd7e3] font-medium">Min. Takte</span>
                        <input
                          type="number"
                          min={1}
                          max={64}
                          disabled={isBuilding}
                          value={minBars}
                          onChange={(e) => setMinBars(Math.max(1, Number(e.target.value) || 2))}
                          className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] disabled:opacity-50"
                        />
                      </label>
                      <span className="col-span-2 text-[10px] text-[#7c8798] block">
                        Filtert winzige 1-Takt-/2-Noten-Schnipsel automatisch raus.
                      </span>
                    </div>

                    {!scanData?.is_large_library ? (
                      <label className="space-y-1 block">
                        <span className="text-[#cfd7e3] font-medium">Sorter-Filter</span>
                        <select
                          disabled={isBuilding}
                          value={buildScope}
                          onChange={(e) =>
                            setBuildScope(e.target.value as 'valid' | 'reviewed' | 'keep')
                          }
                          className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-50"
                        >
                          <option value="valid">Alle gültigen</option>
                          <option value="reviewed">Nur „Geprüft“</option>
                          <option value="keep">Nur „Behalten“</option>
                        </select>
                        <label className="inline-flex items-center gap-1.5 pt-1 text-[11px] text-[#b4bfce] cursor-pointer">
                          <input
                            type="checkbox"
                            disabled={isBuilding}
                            checked={requireTxt}
                            onChange={(e) => setRequireTxt(e.target.checked)}
                            className="accent-[#5eb1e6]"
                          />
                          Nur mit .txt-Datei
                        </label>
                      </label>
                    ) : (
                      <div className="p-2.5 rounded bg-[#14181e] border border-[#272e3a] text-[10.5px] text-[#95a4b8] leading-relaxed space-y-1.5">
                        <label className="flex items-start gap-2 cursor-pointer text-[#dce6f4]">
                          <input
                            type="checkbox"
                            disabled={isBuilding}
                            checked={mergeKits}
                            onChange={(e) => setMergeKits(e.target.checked)}
                            className="accent-[#5eb1e6] mt-0.5"
                          />
                          <span>
                            <strong>Kits automatisch mergen (empfohlen)</strong>
                            <span className="block text-[10px] text-[#8595aa]">
                              Führt Stems in <code>Kits/*</code> (Cinematic, Ulti-kit, Mixed, Trap,
                              Piano&amp;Strings) synchron zu Mehrspur-Arrangements zusammen.
                            </span>
                          </span>
                        </label>
                        <div className="text-[10px] text-[#7c8ca1]">
                          REMI+ v2 Auto-Tagging: <code>TYPE_*</code>, <code>TIER_*</code>, echtes
                          Genre, Moods &amp; Besetzung (<code>HAS_*</code>) aus deiner Ordnerstruktur.
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 4. Val Split */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-[#cfd7e3] font-medium">
                        4. Validierungs-Anteil (leak-frei nach Phrasen-Gruppe)
                      </span>
                      <span className="font-mono text-[#7cc4f0] font-semibold">{valRatioPct}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={30}
                      step={5}
                      disabled={isBuilding}
                      value={valRatioPct}
                      onChange={(e) => setValRatioPct(Number(e.target.value))}
                      className="w-full accent-[#5eb1e6] cursor-pointer disabled:opacity-50"
                    />
                  </div>

                  {/* Live Multi-Core Build Progress */}
                  {isBuilding && buildStatus && (
                    <div className="p-3 rounded-lg bg-[#12161d] border border-[#2d4057] space-y-2">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="text-[#cfe4fa] font-medium truncate">
                          {buildStatus.message}
                        </span>
                        <span className="font-mono text-[#7cc4f0] shrink-0">
                          {buildProgressPct}% · Rest ~{formatEtaShort(buildStatus.eta_sec)}
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-[#0d1015] overflow-hidden border border-[#253244]">
                        <div
                          className="h-full bg-[#4ea1d3] transition-all duration-300"
                          style={{ width: `${buildProgressPct}%` }}
                        />
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 text-[10.5px] font-mono text-[#99a7ba]">
                        <span>
                          Behalten: <strong className="text-emerald-300">{formatNumberDe(buildStatus.kept_songs)}</strong>
                        </span>
                        <span>
                          Tonart-Dup: <strong className="text-amber-300">{formatNumberDe(buildStatus.skipped_transp_dupes)}</strong>
                        </span>
                        <span>
                          Exakt-Dup: <strong>{formatNumberDe(buildStatus.skipped_exact_dupes)}</strong>
                        </span>
                        <span>
                          {buildStatus.files_per_sec} Dat/s
                        </span>
                      </div>
                    </div>
                  )}

                  {isBuilding ? (
                    <button
                      type="button"
                      onClick={() => void handleCancelBuild()}
                      className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-xs font-semibold bg-rose-700 hover:bg-rose-600 text-white transition-colors"
                    >
                      <Square className="w-3.5 h-3.5 fill-current" />
                      Build abbrechen
                    </button>
                  ) : (
                    <button
                      type="submit"
                      disabled={!scanData || scanData.summary.total_midi === 0}
                      className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-xs font-semibold bg-[#3675a3] hover:bg-[#4187ba] disabled:opacity-45 text-white transition-colors"
                    >
                      <Package className="w-4 h-4" />
                      Multi-Core Snapshot bauen (
                      {formatNumberDe(scanData?.summary.total_midi ?? 0)} Dateien prüfen)
                    </button>
                  )}

                  {buildError && (
                    <div className="p-2.5 rounded bg-rose-950/40 border border-rose-700/50 text-rose-200">
                      {buildError}
                    </div>
                  )}

                  {buildSuccess && (
                    <div className="p-3 rounded bg-emerald-950/40 border border-emerald-700/50 text-emerald-200 space-y-1.5">
                      <div className="font-semibold flex items-center gap-1.5">
                        <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                        Snapshot „{buildSuccess.name}“ fertig in{' '}
                        {buildSuccess.stats.build_time_sec ?? '?'}s!
                      </div>
                      <div className="text-[11px] text-emerald-200/90">
                        Train: <strong>{formatNumberDe(buildSuccess.stats.train_songs)} Phrasen</strong> (
                        {formatNumberDe(buildSuccess.stats.train_tokens)} Tokens) · Val:{' '}
                        <strong>{formatNumberDe(buildSuccess.stats.val_songs)} Phrasen</strong> (
                        {formatNumberDe(buildSuccess.stats.val_tokens)} Tokens) ·{' '}
                        {formatBytesDe(buildSuccess.stats.disk_size_bytes)}
                      </div>
                      {(buildSuccess.stats.merged_kits_count ||
                        buildSuccess.stats.skipped_transp_dupes ||
                        buildSuccess.stats.skipped_exact_dupes ||
                        buildSuccess.stats.skipped_short) ? (
                        <div className="text-[10.5px] text-emerald-300/80 font-mono">
                          {buildSuccess.stats.merged_kits_count
                            ? `Gemerged: ${formatNumberDe(buildSuccess.stats.merged_kits_count)} Kits (aus ${formatNumberDe(buildSuccess.stats.kit_stems_merged ?? 0)} Stems) · `
                            : ''}
                          Bereinigt: {formatNumberDe(buildSuccess.stats.skipped_transp_dupes ?? 0)}{' '}
                          Tonart-Duplikate ·{' '}
                          {formatNumberDe(buildSuccess.stats.skipped_exact_dupes ?? 0)} exakte
                          Duplikate · {formatNumberDe(buildSuccess.stats.skipped_short ?? 0)} zu kurz
                        </div>
                      ) : null}
                    </div>
                  )}
                </form>

                {/* Existing Snapshots List */}
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[#dce4ef] flex items-center gap-1.5">
                      <HardDrive className="w-3.5 h-3.5 text-[#5eb1e6]" />
                      Gespeicherte Snapshots ({snapshots.length})
                    </span>
                    <button
                      type="button"
                      onClick={() => void loadSnapshots()}
                      className="text-[11px] text-[#7cc4f0] hover:underline"
                    >
                      Aktualisieren
                    </button>
                  </div>

                  {snapshots.length === 0 ? (
                    <div className="p-4 rounded-lg bg-[#14181e] border border-[#262d38] text-center text-[#7e8999]">
                      Noch kein tokenisierter Snapshot vorhanden.
                    </div>
                  ) : (
                    <div className="space-y-2">
                      {snapshots.map((snap) => (
                        <div
                          key={snap.name}
                          className="p-3 rounded-lg bg-[#1c2026] border border-[#2b323e] space-y-1.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2 min-w-0">
                              <span className="font-mono font-semibold text-white truncate">
                                {snap.name}
                              </span>
                              <span className="px-1.5 py-0.5 rounded bg-[#232b36] border border-[#323d4c] font-mono text-[10px] text-[#8dc8f2]">
                                {snap.tokenizer_version}
                              </span>
                            </div>
                            <button
                              type="button"
                              onClick={() => void handleDeleteSnapshot(snap.name)}
                              className="p-1 rounded text-[#7f8998] hover:text-rose-400 hover:bg-[#262c35] transition-colors"
                              title={`Snapshot „${snap.name}“ löschen`}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                          <div className="grid grid-cols-3 gap-2 text-[11px] font-mono">
                            <div className="text-[#b8c4d4]">
                              Train:{' '}
                              <strong className="text-white">
                                {formatNumberDe(snap.stats.train_songs)}
                              </strong>{' '}
                              ({formatNumberDe(snap.stats.train_tokens)} T.)
                            </div>
                            <div className="text-[#b8c4d4]">
                              Val:{' '}
                              <strong className="text-white">
                                {formatNumberDe(snap.stats.val_songs)}
                              </strong>{' '}
                              ({formatNumberDe(snap.stats.val_tokens)} T.)
                            </div>
                            <div className="text-right text-[#8d98a8]">
                              {formatBytesDe(snap.stats.disk_size_bytes)}
                            </div>
                          </div>
                          {snap.stats.type_counts &&
                            Object.keys(snap.stats.type_counts).length > 0 && (
                              <div className="flex flex-wrap gap-1 pt-0.5">
                                {Object.entries(snap.stats.type_counts).map(([t, cnt]) => (
                                  <span
                                    key={t}
                                    className="px-1.5 py-0.5 rounded bg-sky-950/45 border border-sky-800/50 text-[10px] font-mono text-sky-200"
                                  >
                                    {t.replace('TYPE_', '')}: {formatNumberDe(cnt)}
                                  </span>
                                ))}
                                {snap.stats.merged_kits_count ? (
                                  <span className="px-1.5 py-0.5 rounded bg-emerald-950/45 border border-emerald-800/50 text-[10px] font-mono text-emerald-200">
                                    Kits gemerged: {formatNumberDe(snap.stats.merged_kits_count)}
                                  </span>
                                ) : null}
                              </div>
                            )}
                          {snap.stats.genre_counts &&
                            Object.keys(snap.stats.genre_counts).length > 0 && (
                              <div className="flex flex-wrap gap-1 pt-0.5">
                                {Object.entries(snap.stats.genre_counts).map(([g, cnt]) => (
                                  <span
                                    key={g}
                                    className="px-1.5 py-0.5 rounded bg-[#14181e] border border-[#272e39] text-[10px] text-[#9eb0c7]"
                                  >
                                    {g}: {formatNumberDe(cnt)}
                                  </span>
                                ))}
                              </div>
                            )}
                          <div className="text-[10.5px] text-[#788394] flex items-center justify-between gap-2">
                            <span className="truncate font-mono">{snap.output_dir}</span>
                            <span className="shrink-0">
                              {new Date(snap.created_at).toLocaleString('de-DE', {
                                dateStyle: 'short',
                                timeStyle: 'short',
                              })}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
};
