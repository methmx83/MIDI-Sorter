import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Flame,
  FolderOpen,
  HardDrive,
  History,
  Info,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
import type {
  DatasetSnapshotManifest,
  GpuTelemetryResponse,
  MlHealthResponse,
  TrainingMetricPoint,
  TrainingRunDetail,
  TrainingRunSummary,
  TrainingStatusResponse,
} from '../types/ml';
import {
  deleteTrainingRun,
  fetchGpuTelemetry,
  fetchMlHealth,
  fetchMlSnapshots,
  fetchTrainingRunDetail,
  fetchTrainingRuns,
  fetchTrainingStatus,
  startTrainingRun,
  stopTrainingRun,
} from '../utils/mlApi';

const BACKEND_START_CMD =
  'call Z:\\Coding\\miniconda3\\Scripts\\activate.bat && call conda activate MIDI-Sorter_env && uvicorn ml.server:app --host 127.0.0.1 --port 8765';

interface TrainingTabProps {
  onTrainingActiveChange?: (isRunning: boolean) => void;
  onJumpToDatasetTab?: () => void;
}

function formatNumberDe(n: number): string {
  return Math.round(n).toLocaleString('de-DE');
}

function formatParams(n: number): string {
  if (!n) return '–';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function formatBytesDe(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDurationShort(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return '–';
  const s = Math.round(sec);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  if (mins >= 60) {
    const hrs = Math.floor(mins / 60);
    const m = mins % 60;
    return `${hrs}h ${m}m`;
  }
  return `${mins}:${rem.toString().padStart(2, '0')}`;
}

function stateBadge(state?: string): { label: string; cls: string } {
  switch (state) {
    case 'running':
    case 'starting':
      return {
        label: state === 'starting' ? 'Startet…' : 'Läuft',
        cls: 'bg-emerald-950/60 border-emerald-700/60 text-emerald-300',
      };
    case 'completed':
      return {
        label: 'Fertig',
        cls: 'bg-sky-950/60 border-sky-700/60 text-sky-200',
      };
    case 'stopped':
      return {
        label: 'Gestoppt',
        cls: 'bg-amber-950/60 border-amber-700/60 text-amber-200',
      };
    case 'failed':
      return {
        label: 'Fehler',
        cls: 'bg-rose-950/60 border-rose-700/60 text-rose-200',
      };
    default:
      return {
        label: 'Bereit',
        cls: 'bg-[#222730] border-[#343c4a] text-[#9aa5b5]',
      };
  }
}

/** Schlankes, klares SVG-Loss-Diagramm ohne schwere externe Chart-Libraries. */
const LossChart: React.FC<{ metrics: TrainingMetricPoint[] }> = ({ metrics }) => {
  const width = 680;
  const height = 220;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const trainPts = metrics.filter((m) => m.train_loss !== null && Number.isFinite(m.train_loss));
  const valPts = metrics.filter((m) => m.val_loss !== null && Number.isFinite(m.val_loss));

  if (trainPts.length < 2 && valPts.length < 1) {
    return (
      <div className="h-[220px] rounded-lg bg-[#111419] border border-[#252c37] flex flex-col items-center justify-center text-xs text-[#7c8797] gap-1.5">
        <Activity className="w-5 h-5 text-[#4d596b]" />
        <span>Noch keine Loss-Daten vorhanden. Starte links dein erstes Training!</span>
      </div>
    );
  }

  const allSteps = metrics.map((m) => m.step);
  const minStep = Math.min(...allSteps);
  const maxStep = Math.max(minStep + 1, ...allSteps);

  const allLosses = [
    ...trainPts.map((m) => m.train_loss as number),
    ...valPts.map((m) => m.val_loss as number),
  ];
  const rawMinY = Math.min(...allLosses);
  const rawMaxY = Math.max(...allLosses);
  const ySpan = Math.max(0.2, rawMaxY - rawMinY);
  const minY = Math.max(0, rawMinY - ySpan * 0.08);
  const maxY = rawMaxY + ySpan * 0.08;

  const xOf = (step: number) => padL + ((step - minStep) / (maxStep - minStep)) * plotW;
  const yOf = (loss: number) => padT + (1 - (loss - minY) / Math.max(1e-6, maxY - minY)) * plotH;

  const trainPolyline = trainPts.map((m) => `${xOf(m.step).toFixed(1)},${yOf(m.train_loss!).toFixed(1)}`).join(' ');
  const valPolyline = valPts.map((m) => `${xOf(m.step).toFixed(1)},${yOf(m.val_loss!).toFixed(1)}`).join(' ');

  let bestValPt: TrainingMetricPoint | null = null;
  for (const pt of valPts) {
    if (!bestValPt || (pt.val_loss as number) < (bestValPt.val_loss as number)) {
      bestValPt = pt;
    }
  }

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + (maxY - minY) * (1 - f));
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(minStep + (maxStep - minStep) * f));

  return (
    <div className="rounded-lg bg-[#111419] border border-[#252c37] p-2.5 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px]">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5 text-[#b9d7ee]">
            <span className="w-3 h-0.5 rounded bg-[#5eb1e6] inline-block" />
            Train Loss
          </span>
          <span className="inline-flex items-center gap-1.5 text-emerald-300">
            <span className="w-3 h-0.5 rounded bg-emerald-400 inline-block" />
            Val Loss (Prüfungs-Songs)
          </span>
        </div>
        {bestValPt && (
          <span className="font-mono text-[10.5px] text-emerald-300">
            ★ best.pt: Val {bestValPt.val_loss?.toFixed(3)} bei Step {bestValPt.step}
          </span>
        )}
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-[200px] block select-none">
        {/* Horizontal Gridlines & Y Labels */}
        {yTicks.map((val, idx) => {
          const y = yOf(val);
          return (
            <g key={`y-${idx}`}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#202631" strokeWidth="1" />
              <text
                x={padL - 6}
                y={y + 3.5}
                textAnchor="end"
                fill="#768294"
                fontSize="10"
                fontFamily="var(--font-mono)"
              >
                {val.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* X Labels */}
        {xTicks.map((stepVal, idx) => {
          const x = xOf(stepVal);
          return (
            <text
              key={`x-${idx}`}
              x={x}
              y={height - 6}
              textAnchor="middle"
              fill="#768294"
              fontSize="10"
              fontFamily="var(--font-mono)"
            >
              {stepVal}
            </text>
          );
        })}

        {/* Train Loss Line */}
        {trainPts.length >= 2 && (
          <polyline
            fill="none"
            stroke="#5eb1e6"
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={trainPolyline}
          />
        )}

        {/* Val Loss Line & Dots */}
        {valPts.length >= 2 && (
          <polyline
            fill="none"
            stroke="#34d399"
            strokeWidth="2.2"
            strokeLinejoin="round"
            strokeLinecap="round"
            points={valPolyline}
          />
        )}
        {valPts.map((pt) => (
          <circle
            key={`v-${pt.step}`}
            cx={xOf(pt.step)}
            cy={yOf(pt.val_loss!)}
            r={bestValPt && pt.step === bestValPt.step ? 4.5 : 2.8}
            fill={bestValPt && pt.step === bestValPt.step ? '#fbbf24' : '#34d399'}
            stroke="#111419"
            strokeWidth="1"
          >
            <title>{`Step ${pt.step} · Val Loss: ${pt.val_loss?.toFixed(4)}`}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
};

export const TrainingTab: React.FC<TrainingTabProps> = ({
  onTrainingActiveChange,
  onJumpToDatasetTab,
}) => {
  const [health, setHealth] = useState<MlHealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState<boolean>(false);
  const [checking, setChecking] = useState<boolean>(true);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  const [gpu, setGpu] = useState<GpuTelemetryResponse | null>(null);
  const [snapshots, setSnapshots] = useState<DatasetSnapshotManifest[]>([]);
  const [runs, setRuns] = useState<TrainingRunSummary[]>([]);
  const [modelsDir, setModelsDir] = useState<string>('X:\\AI-FINETUNING\\Auftakt-AI-MIDI\\models');

  const [activeStatus, setActiveStatus] = useState<TrainingStatusResponse | null>(null);
  const [inspectedRunName, setInspectedRunName] = useState<string | null>(null);
  const [inspectedRun, setInspectedRun] = useState<TrainingRunDetail | null>(null);

  // Form State (bewusst schlank & verständlich)
  const [selectedSnapshot, setSelectedSnapshot] = useState<string>('');
  const [runName, setRunName] = useState<string>('mmx_large_run1');
  const [preset, setPreset] = useState<'mini' | 'small' | 'medium' | 'large' | 'xl'>('large');
  const [maxSteps, setMaxSteps] = useState<number>(20000);
  const [contextLen, setContextLen] = useState<number>(4096);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [gradAccumSteps, setGradAccumSteps] = useState<number>(4);
  const [packSequences, setPackSequences] = useState<boolean>(true);
  const [learningRate, setLearningRate] = useState<string>('0.0003');
  const [transposeRange, setTransposeRange] = useState<number>(5);

  const [resumeOpen, setResumeOpen] = useState<boolean>(false);
  const [resumeCheckpoint, setResumeCheckpoint] = useState<string>('');
  const [resumeMode, setResumeMode] = useState<'resume' | 'finetune'>('resume');

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [stopping, setStopping] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [logsExpanded, setLogsExpanded] = useState<boolean>(true);

  const wasRunningRef = useRef<boolean>(false);

  const suggestNextRunName = useCallback(
    (snap: string, modelPreset: string, existingRuns: TrainingRunSummary[]) => {
      const basePrefix = (snap || 'midi').split('_')[0].slice(0, 12) || 'midi';
      const used = new Set(existingRuns.map((r) => r.run_name.toLowerCase()));
      for (let i = 1; i <= 99; i++) {
        const candidate = `${basePrefix}_${modelPreset}_run${i}`;
        if (!used.has(candidate.toLowerCase())) return candidate;
      }
      return `${basePrefix}_${modelPreset}_run`;
    },
    []
  );

  const refreshRunsAndSnapshots = useCallback(async () => {
    const [snapsRes, runsRes] = await Promise.all([fetchMlSnapshots(), fetchTrainingRuns()]);
    setSnapshots(snapsRes.snapshots);
    setRuns(runsRes.runs);
    setModelsDir(runsRes.models_dir);
    setSelectedSnapshot((prev) => {
      if (prev && snapsRes.snapshots.some((s) => s.name === prev)) return prev;
      return snapsRes.snapshots[0]?.name ?? '';
    });
    return { snaps: snapsRes.snapshots, runsList: runsRes.runs };
  }, []);

  const loadRunDetail = useCallback(async (name: string) => {
    try {
      const detail = await fetchTrainingRunDetail(name);
      setInspectedRun(detail);
      setInspectedRunName(name);
    } catch {
      // Ignore missing run
    }
  }, []);

  const initConnection = useCallback(async () => {
    setChecking(true);
    setActionError(null);
    try {
      const [h, g, st] = await Promise.all([
        fetchMlHealth(),
        fetchGpuTelemetry(),
        fetchTrainingStatus(),
      ]);
      setHealth(h);
      setGpu(g);
      setActiveStatus(st);
      setBackendOffline(false);
      onTrainingActiveChange?.(st.is_running);
      wasRunningRef.current = st.is_running;

      const { snaps, runsList } = await refreshRunsAndSnapshots();
      if (st.active_run_name) {
        setInspectedRunName(st.active_run_name);
      } else if (runsList.length > 0) {
        void loadRunDetail(runsList[0].run_name);
      }
      if (snaps.length > 0) {
        const isLargeSnap = (snaps[0].stats.train_tokens ?? 0) > 10_000_000;
        const initPreset = isLargeSnap ? 'large' : 'mini';
        setPreset(initPreset);
        setContextLen(isLargeSnap ? 4096 : 1024);
        setBatchSize(isLargeSnap ? 8 : 16);
        setGradAccumSteps(isLargeSnap ? 4 : 1);
        setMaxSteps(isLargeSnap ? 20000 : 1500);
        setRunName(suggestNextRunName(snaps[0].name, initPreset, runsList));
      }
    } catch {
      setHealth(null);
      setBackendOffline(true);
      onTrainingActiveChange?.(false);
    } finally {
      setChecking(false);
    }
  }, [onTrainingActiveChange, refreshRunsAndSnapshots, loadRunDetail, suggestNextRunName]);

  useEffect(() => {
    void initConnection();
  }, [initConnection]);

  // Live Polling für GPU-Telemetrie & Trainingsstatus
  useEffect(() => {
    if (backendOffline) return;
    const intervalMs = activeStatus?.is_running ? 1500 : 3500;
    const id = window.setInterval(async () => {
      try {
        const [g, st] = await Promise.all([fetchGpuTelemetry(), fetchTrainingStatus()]);
        setGpu(g);
        setActiveStatus(st);
        onTrainingActiveChange?.(st.is_running);

        // Wenn Training gerade beendet wurde -> Run-Liste & Detail sofort aktualisieren
        if (wasRunningRef.current && !st.is_running) {
          setStopping(false);
          const { runsList } = await refreshRunsAndSnapshots();
          if (st.active_run_name) {
            await loadRunDetail(st.active_run_name);
          } else if (runsList[0]) {
            await loadRunDetail(runsList[0].run_name);
          }
        }
        wasRunningRef.current = st.is_running;
      } catch {
        // Backend vorübergehend nicht erreichbar
      }
    }, intervalMs);

    return () => window.clearInterval(id);
  }, [
    backendOffline,
    activeStatus?.is_running,
    onTrainingActiveChange,
    refreshRunsAndSnapshots,
    loadRunDetail,
  ]);

  const isRunning = Boolean(activeStatus?.is_running);

  // Welchen Run zeigen wir rechts an? Wenn aktiv und ausgewählt (oder kein anderer gewählt), Live-Status!
  const showingLive =
    Boolean(activeStatus?.active_run_name) &&
    (!inspectedRunName || inspectedRunName === activeStatus?.active_run_name);

  const displayedStatus = showingLive ? activeStatus?.status : inspectedRun?.status ?? null;
  const displayedConfig = showingLive ? activeStatus?.config : inspectedRun?.config ?? null;
  const displayedMetrics = showingLive ? activeStatus?.metrics ?? [] : inspectedRun?.metrics ?? [];
  const displayedLogs = showingLive ? activeStatus?.logs ?? [] : inspectedRun?.logs ?? [];
  const displayedRunName = showingLive
    ? activeStatus?.active_run_name
    : inspectedRun?.run_name ?? null;

  const allCheckpoints = useMemo(() => {
    const list: Array<{
      path: string;
      label: string;
      runName: string;
      step: number;
      preset: string;
      contextLen: number;
      snapshotName: string;
    }> = [];
    for (const r of runs) {
      for (const ck of r.checkpoints) {
        list.push({
          path: ck.path,
          label: `${r.run_name} / ${ck.filename} (Step ${r.status.step ?? '?'} · Val ${
            r.status.best_val_loss ? r.status.best_val_loss.toFixed(3) : '–'
          })`,
          runName: r.run_name,
          step: r.status.step ?? 0,
          preset: r.config.preset,
          contextLen: r.config.context_len,
          snapshotName: r.config.snapshot_name,
        });
      }
    }
    return list;
  }, [runs]);

  const selectedResumeCkpt = useMemo(
    () =>
      resumeOpen && resumeCheckpoint
        ? allCheckpoints.find((ck) => ck.path === resumeCheckpoint) ?? null
        : null,
    [resumeOpen, resumeCheckpoint, allCheckpoints]
  );

  const isTrueResume = Boolean(selectedResumeCkpt && resumeMode === 'resume');
  const resumeCurrentStep = isTrueResume ? selectedResumeCkpt?.step ?? 0 : 0;

  const selectedSnapshotObj = useMemo(
    () => snapshots.find((s) => s.name === selectedSnapshot) ?? null,
    [snapshots, selectedSnapshot]
  );

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedSnapshot) {
      setActionError('Bitte zuerst im Datensatz-Tab einen Snapshot erstellen.');
      return;
    }
    const lrNum = Number(learningRate.replace(',', '.'));
    if (!Number.isFinite(lrNum) || lrNum <= 0 || lrNum > 0.05) {
      setActionError('Bitte eine gültige Learning Rate eingeben (z. B. 0.0003).');
      return;
    }

    if (isTrueResume && maxSteps <= resumeCurrentStep) {
      setActionError(
        `Der Ziel-Step (${formatNumberDe(maxSteps)}) muss größer als der aktuelle Step (${formatNumberDe(
          resumeCurrentStep
        )}) sein.`
      );
      return;
    }

    setSubmitting(true);
    setActionError(null);
    setActionMessage(null);
    try {
      const res = await startTrainingRun({
        run_name: runName,
        snapshot_name: selectedSnapshot,
        preset,
        context_len: contextLen,
        batch_size: batchSize,
        grad_accum_steps: gradAccumSteps,
        pack_sequences: packSequences,
        max_steps: maxSteps,
        learning_rate: lrNum,
        transpose_range: transposeRange,
        eval_every: maxSteps <= 500 ? 25 : maxSteps <= 5000 ? 50 : 100,
        save_every: maxSteps <= 500 ? 100 : maxSteps <= 5000 ? 250 : 500,
        resume_checkpoint: resumeOpen && resumeCheckpoint ? resumeCheckpoint : null,
        resume_mode: resumeMode,
      });
      setInspectedRunName(res.run_name);
      wasRunningRef.current = true;
      onTrainingActiveChange?.(true);
      setActionMessage(`Training „${res.run_name}“ auf der GPU gestartet!`);
      const [st] = await Promise.all([fetchTrainingStatus(), refreshRunsAndSnapshots()]);
      setActiveStatus(st);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Start fehlgeschlagen.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleStopTraining = async () => {
    setStopping(true);
    setActionError(null);
    try {
      const res = await stopTrainingRun(false);
      setActionMessage(res.message);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Stoppen fehlgeschlagen.');
      setStopping(false);
    }
  };

  const handlePrepareResume = (run: TrainingRunSummary) => {
    const latest = run.checkpoints.find((c) => c.kind === 'latest') ?? run.checkpoints[0];
    if (!latest) return;
    setResumeOpen(true);
    setResumeCheckpoint(latest.path);
    setResumeMode('resume');
    setRunName(run.run_name);
    if (snapshots.some((s) => s.name === run.config.snapshot_name)) {
      setSelectedSnapshot(run.config.snapshot_name);
    }
    if (
      run.config.preset === 'mini' ||
      run.config.preset === 'small' ||
      run.config.preset === 'medium' ||
      run.config.preset === 'large' ||
      run.config.preset === 'xl'
    ) {
      setPreset(run.config.preset);
    }
    setContextLen(run.config.context_len);
    setBatchSize(run.config.batch_size);
    setGradAccumSteps(run.config.grad_accum_steps ?? 1);
    setPackSequences(run.config.pack_sequences ?? true);
    if (run.config.learning_rate) {
      setLearningRate(String(run.config.learning_rate));
    }
    const curStep = run.status.step ?? 0;
    const prevTarget = run.status.total_steps ?? run.config.max_steps ?? 0;
    // Wenn das Training vorzeitig gestoppt wurde, das ursprüngliche große Gesamtziel behalten
    // (damit die Lernrate nicht zu früh abgebremst wird!)
    const nextTarget =
      prevTarget > curStep + 500
        ? prevTarget
        : curStep + (curStep >= 5000 ? 10000 : curStep >= 2000 ? 5000 : 2000);
    setMaxSteps(nextTarget);
    setActionMessage(
      `Weitertrainieren für „${run.run_name}“ vorbereitet (aktuell Step ${formatNumberDe(
        curStep
      )} → Ziel-Step ${formatNumberDe(nextTarget)}, +${formatNumberDe(
        nextTarget - curStep
      )} zusätzliche Steps).`
    );
  };

  const handleDeleteRun = async (name: string) => {
    try {
      await deleteTrainingRun(name);
      if (inspectedRunName === name) {
        setInspectedRun(null);
        setInspectedRunName(null);
      }
      await refreshRunsAndSnapshots();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Run konnte nicht gelöscht werden.');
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

  const progressPct =
    displayedStatus && displayedStatus.total_steps && displayedStatus.total_steps > 0
      ? Math.min(100, Math.round(((displayedStatus.step ?? 0) / displayedStatus.total_steps) * 100))
      : 0;

  const badge = stateBadge(displayedStatus?.state);

  return (
    <div className="flex-1 flex flex-col min-h-0 bg-[#16181c] overflow-hidden">
      {/* Top GPU Telemetry & Status Strip */}
      <div className="px-4 py-2.5 bg-[#191c22] border-b border-[#292f38] flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex flex-wrap items-center gap-2.5 min-w-0">
          {checking ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-[#222730] border border-[#323a47] text-[#98a3b3]">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#5eb1e6]" />
              Verbinde mit Trainings-Backend…
            </span>
          ) : backendOffline ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-amber-950/50 border border-amber-700/60 text-amber-200">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              ML-Backend offline (Port 8765)
            </span>
          ) : gpu?.available ? (
            <div className="inline-flex flex-wrap items-center gap-2.5 px-3 py-1 rounded text-xs bg-[#141a22] border border-[#2b3847] text-[#d6e4f2]">
              <span className="inline-flex items-center gap-1.5 font-medium text-emerald-300">
                <Cpu className="w-3.5 h-3.5" />
                {gpu.name}
              </span>
              <span className="text-[#4a5768]">|</span>
              <span className="font-mono text-[11.5px] tabular-nums">
                VRAM{' '}
                <strong className="text-white">
                  {gpu.memory_used_gb?.toFixed(1)} / {gpu.memory_total_gb?.toFixed(1)} GB
                </strong>
              </span>
              <span className="text-[#4a5768]">·</span>
              <span className="font-mono text-[11.5px] tabular-nums">
                Auslastung <strong className="text-[#7cc4f0]">{gpu.utilization_percent}%</strong>
              </span>
              <span className="text-[#4a5768]">·</span>
              <span className="inline-flex items-center gap-1 font-mono text-[11.5px] tabular-nums text-[#c4d0de]">
                <Flame className="w-3 h-3 text-amber-400" />
                {gpu.temperature_c}°C · {gpu.power_w} W
              </span>
            </div>
          ) : (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs bg-[#222730] border border-[#323a47] text-[#cfd7e3]">
              <Cpu className="w-3.5 h-3.5 text-[#5eb1e6]" />
              {health?.hardware.gpu_name ?? 'CPU-Modus'}
            </span>
          )}

          {!backendOffline && (
            <span className={`px-2 py-0.5 rounded text-[11px] font-medium border ${badge.cls}`}>
              {isRunning ? `Training aktiv · ${activeStatus?.active_run_name}` : badge.label}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() =>
              backendOffline ? void initConnection() : void refreshRunsAndSnapshots()
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-[#253241] hover:bg-[#2e3f52] border border-[#4ea1d3]/60 text-[#dceeff] transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            {backendOffline ? 'Erneut verbinden' : 'Aktualisieren'}
          </button>
        </div>
      </div>

      {/* Offline View */}
      {backendOffline ? (
        <div className="flex-1 flex items-center justify-center p-6 overflow-y-auto">
          <div className="w-full max-w-2xl rounded-lg bg-[#1c2026] border border-[#2e3541] p-6 space-y-4">
            <div className="flex items-start gap-3">
              <div className="w-10 h-10 rounded-lg bg-amber-950/60 border border-amber-700/50 flex items-center justify-center shrink-0">
                <Terminal className="w-5 h-5 text-amber-400" />
              </div>
              <div className="space-y-1">
                <h2 className="text-base font-semibold text-white">
                  Lokales ML-Backend nicht verbunden
                </h2>
                <p className="text-xs text-[#98a2b0] leading-relaxed">
                  Starte einfach <code>START-MIDI-SORTER.cmd</code> oder das Python-Backend in{' '}
                  <code className="text-[#8ac8f5]">MIDI-Sorter_env</code>, um direkt auf deiner RTX
                  5090 zu trainieren.
                </p>
              </div>
            </div>
            <div className="p-3.5 rounded bg-[#12151a] border border-[#2a313d] space-y-2">
              <div className="flex items-center justify-between text-[11px] text-[#8b95a4]">
                <span>Startbefehl für Port 8765:</span>
                <button
                  type="button"
                  onClick={handleCopyCmd}
                  className="inline-flex items-center gap-1 text-[#7cc4f0] hover:underline"
                >
                  {copiedCmd ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                  {copiedCmd ? 'Kopiert' : 'Kopieren'}
                </button>
              </div>
              <pre className="text-[11.5px] font-mono text-[#d8e5f5] whitespace-pre-wrap break-all">
                {BACKEND_START_CMD}
              </pre>
            </div>
          </div>
        </div>
      ) : (
        /* Main 2-Column Training Workspace */
        <div className="flex-1 flex flex-col lg:flex-row min-h-0 overflow-hidden">
          {/* LEFT COLUMN: Clean & Understandable Training Configuration */}
          <aside className="w-full lg:w-[410px] xl:w-[430px] shrink-0 overflow-y-auto p-4 bg-[#181b21] border-b lg:border-b-0 lg:border-r border-[#292f38]">
            <form onSubmit={handleStartTraining} className="space-y-4 text-xs">
              <div>
                <h2 className="text-sm font-semibold text-white">Training konfigurieren</h2>
                <p className="text-[11.5px] text-[#8a94a4] mt-0.5">
                  Alle Standardwerte passen direkt für deine 47 Songs auf der RTX 5090 — du kannst
                  einfach starten und beim Zuschauen lernen.
                </p>
              </div>

              {/* 1. Snapshot Selection */}
              <div className="space-y-1.5">
                <label className="font-medium text-[#d4dce7] block">1. Datensatz-Snapshot</label>
                {snapshots.length === 0 ? (
                  <div className="p-3 rounded bg-amber-950/35 border border-amber-700/50 text-amber-200 space-y-2">
                    <p>Noch kein tokenisierter Snapshot gefunden.</p>
                    {onJumpToDatasetTab && (
                      <button
                        type="button"
                        onClick={onJumpToDatasetTab}
                        className="text-[#7cc4f0] hover:underline font-medium"
                      >
                        → Zum Datensatz-Tab wechseln und Snapshot erstellen
                      </button>
                    )}
                  </div>
                ) : (
                  <>
                    <select
                      disabled={isRunning}
                      value={selectedSnapshot}
                      onChange={(e) => {
                        const nextSnap = e.target.value;
                        setSelectedSnapshot(nextSnap);
                        if (!resumeOpen) {
                          setRunName(suggestNextRunName(nextSnap, preset, runs));
                        }
                      }}
                      className="w-full px-2.5 py-2 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    >
                      {snapshots.map((s) => (
                        <option key={s.name} value={s.name}>
                          {s.name} ({s.stats.train_songs} Train / {s.stats.val_songs} Val)
                        </option>
                      ))}
                    </select>
                    {selectedSnapshotObj && (
                      <div className="text-[11px] text-[#7e8a9b] font-mono">
                        {formatNumberDe(selectedSnapshotObj.stats.train_tokens)} Train-Tokens ·{' '}
                        {formatNumberDe(selectedSnapshotObj.stats.val_tokens)} Val-Tokens · Vocab{' '}
                        {selectedSnapshotObj.vocab_size}
                      </div>
                    )}
                  </>
                )}
              </div>

              {/* 2. Run Name */}
              <label className="space-y-1 block">
                <span className="font-medium text-[#d4dce7]">2. Name des Trainingslaufs</span>
                <input
                  type="text"
                  disabled={isRunning}
                  value={runName}
                  onChange={(e) => setRunName(e.target.value)}
                  placeholder="z. B. mmx_mini_run1"
                  className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                />
                <span className="text-[10.5px] text-[#788394] font-mono block truncate">
                  Speichert nach: {modelsDir}\{runName || '...'}
                </span>
              </label>

              {/* 3. Model Preset */}
              <div className="space-y-1.5">
                <span className="font-medium text-[#d4dce7] block">3. Modellgröße</span>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: 'mini', title: 'Mini', params: '~5M', sub: 'Test / ~50 Songs' },
                      { id: 'small', title: 'Small', params: '~15M', sub: 'Ab ~200 Songs' },
                      { id: 'medium', title: 'Medium', params: '~39M', sub: 'Schnelle Basis' },
                      { id: 'large', title: 'Large', params: '~114M', sub: 'Empf. Library' },
                      { id: 'xl', title: 'XL', params: '~254M', sub: 'Max 5090 (Multi-Tag)' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      disabled={isRunning || (resumeOpen && Boolean(resumeCheckpoint))}
                      onClick={() => {
                        setPreset(opt.id);
                        setRunName(suggestNextRunName(selectedSnapshot, opt.id, runs));
                        if (opt.id === 'xl') {
                          setBatchSize(4);
                          setGradAccumSteps(8);
                          setLearningRate('0.0002');
                        } else if (opt.id === 'large') {
                          setBatchSize(8);
                          setGradAccumSteps(4);
                          setLearningRate('0.0003');
                        } else if (opt.id === 'medium') {
                          setBatchSize(16);
                          setGradAccumSteps(2);
                          setLearningRate('0.0003');
                        }
                      }}
                      className={`p-2 rounded border text-left transition-colors disabled:opacity-50 ${
                        preset === opt.id
                          ? 'bg-[#213345] border-[#5eb1e6]/80 text-white'
                          : 'bg-[#13171d] border-[#2a323e] text-[#98a3b3] hover:border-[#3b4758]'
                      }`}
                    >
                      <div className="font-semibold flex items-center justify-between gap-1">
                        <span>{opt.title}</span>
                        <span className="font-mono text-[10px] text-[#7cc4f0]">{opt.params}</span>
                      </div>
                      <div className="text-[9.5px] text-[#7f8a9a] mt-0.5 truncate">{opt.sub}</div>
                    </button>
                  ))}
                </div>
                <p className="text-[10.5px] text-[#7d8898]">
                  Für SymphonyNet + Library auf deiner RTX 5090 ist <strong>Large (~114M)</strong>{' '}
                  mit <strong>Auto-Gradient-Checkpointing</strong> der ideale Sweet-Spot (für reine
                  47-Song-Tests reicht Mini).
                </p>
              </div>

              {/* 4. Core Hyperparameters */}
              <div className="space-y-1.5">
                <span className="font-medium text-[#d4dce7] block">4. Basis-Parameter &amp; Effizienz</span>
                <div className="grid grid-cols-2 gap-2.5">
                  <label className="space-y-1 block">
                    <span
                      className="text-[11px] text-[#9aa5b5]"
                      title="Gesamt-Ziel-Step (nicht zusätzliche Steps). Du kannst das echte Endziel stehen lassen und jederzeit sauber stoppen."
                    >
                      {isTrueResume ? 'Ziel-Step (Gesamt)' : 'Steps (Gesamt-Ziel)'}
                    </span>
                    <input
                      type="number"
                      min={20}
                      max={500000}
                      step={500}
                      disabled={isRunning}
                      value={maxSteps}
                      onChange={(e) => setMaxSteps(Math.max(20, Number(e.target.value) || 500))}
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    />
                  </label>

                  <label className="space-y-1 block">
                    <span
                      className="text-[11px] text-[#9aa5b5]"
                      title="Wie viele Tokens das Modell gleichzeitig sieht"
                    >
                      Kontextlänge (Tokens)
                    </span>
                    <select
                      disabled={isRunning || (resumeOpen && Boolean(resumeCheckpoint))}
                      value={contextLen}
                      onChange={(e) => setContextLen(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    >
                      <option value={512}>512 (schneller)</option>
                      <option value={1024}>1024 (Standard)</option>
                      <option value={2048}>2048 (langer Kontext)</option>
                      <option value={4096}>4096 (sehr lang · 5090)</option>
                    </select>
                  </label>

                  <label className="space-y-1 block">
                    <span
                      className="text-[11px] text-[#9aa5b5]"
                      title="Mikro-Batch pro GPU-Durchlauf"
                    >
                      Micro-Batch Size
                    </span>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      disabled={isRunning}
                      value={batchSize}
                      onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 8))}
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    />
                  </label>

                  <label className="space-y-1 block">
                    <span
                      className="text-[11px] text-[#9aa5b5]"
                      title="Sammelt mehrere Mikro-Batches für eine große, ruhige effektive Batch-Size"
                    >
                      Grad Accumulation
                    </span>
                    <select
                      disabled={isRunning}
                      value={gradAccumSteps}
                      onChange={(e) => setGradAccumSteps(Number(e.target.value))}
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    >
                      <option value={1}>1× (Batch {batchSize})</option>
                      <option value={2}>2× (Eff. Batch {batchSize * 2})</option>
                      <option value={4}>4× (Eff. Batch {batchSize * 4})</option>
                      <option value={8}>8× (Eff. Batch {batchSize * 8})</option>
                      <option value={16}>16× (Eff. Batch {batchSize * 16})</option>
                    </select>
                  </label>

                  <label className="space-y-1 block col-span-2">
                    <span
                      className="text-[11px] text-[#9aa5b5]"
                      title="From-Scratch: 0.0003 (Large/Medium) bzw. 0.0002 (XL); Fine-Tune: 0.00003"
                    >
                      Learning Rate (From-Scratch empfohlen: 0.0003 · Fine-Tune: 0.00003)
                    </span>
                    <input
                      type="text"
                      disabled={isRunning}
                      value={learningRate}
                      onChange={(e) => setLearningRate(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3] disabled:opacity-50"
                    />
                  </label>
                </div>

                {/* Sequence Packing & Live Epoch Estimate */}
                <div className="p-2.5 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-1.5">
                  <label className="flex items-start gap-2 cursor-pointer text-[#d7e2f0]">
                    <input
                      type="checkbox"
                      disabled={isRunning}
                      checked={packSequences}
                      onChange={(e) => setPackSequences(e.target.checked)}
                      className="accent-[#5eb1e6] mt-0.5"
                    />
                    <span className="text-[11px]">
                      <strong>Sequence Packing aktivieren</strong>{' '}
                      <span className="text-[#8191a6]">
                        (füllt {contextLen}er-Fenster mit mehreren kurzen Loops/Phrasen statt leerem PAD)
                      </span>
                    </span>
                  </label>
                  {selectedSnapshotObj && (
                    <div className="text-[10.5px] font-mono text-[#8ec8f2] pt-0.5">
                      Effektiv: {formatNumberDe(batchSize * gradAccumSteps * contextLen)} Tokens/Step ·{' '}
                      <strong>
                        ~{(
                          (maxSteps * batchSize * gradAccumSteps * contextLen) /
                          Math.max(1, selectedSnapshotObj.stats.train_tokens)
                        ).toFixed(2)}{' '}
                        Epochen
                      </strong>{' '}
                      bei {formatNumberDe(maxSteps)} Steps
                    </div>
                  )}
                  {isTrueResume && (
                    <div
                      className={`text-[10.5px] pt-1 leading-snug ${
                        maxSteps <= resumeCurrentStep
                          ? 'text-rose-300'
                          : maxSteps - resumeCurrentStep < 3000
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                      }`}
                    >
                      {maxSteps <= resumeCurrentStep ? (
                        <>
                          Ziel-Step ({formatNumberDe(maxSteps)}) muss größer als aktueller Step (
                          {formatNumberDe(resumeCurrentStep)}) sein.
                        </>
                      ) : maxSteps - resumeCurrentStep < 3000 ? (
                        <>
                          Resume: Step {formatNumberDe(resumeCurrentStep)} →{' '}
                          {formatNumberDe(maxSteps)} (+
                          {formatNumberDe(maxSteps - resumeCurrentStep)} Steps). Tipp: Kleine
                          Rest-Ziele bremsen die Lernrate stark ab – fürs Weiterlernen lieber direkt
                          dein echtes Endziel (z. B. 25.000–30.000) setzen und bei Bedarf sauber
                          stoppen.
                        </>
                      ) : (
                        <>
                          Resume: Step {formatNumberDe(resumeCurrentStep)} →{' '}
                          {formatNumberDe(maxSteps)} (+
                          {formatNumberDe(maxSteps - resumeCurrentStep)} zusätzliche Steps · frischer
                          Song-Mix aktiv)
                        </>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* 5. Pitch Transposition Augmentation */}
              <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[#d4dce7]">
                    5. Transponier-Augmentation
                  </span>
                  <span className="font-mono text-[#7cc4f0] font-semibold">
                    {transposeRange === 0 ? 'Aus' : `±${transposeRange} Halbtöne`}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={6}
                  step={1}
                  disabled={isRunning}
                  value={transposeRange}
                  onChange={(e) => setTransposeRange(Number(e.target.value))}
                  className="w-full accent-[#5eb1e6] cursor-pointer disabled:opacity-50"
                />
                <p className="text-[10.5px] text-[#7e8a9a] leading-relaxed">
                  Transponiert Melodien &amp; Tonart beim Lernen zufällig hoch/runter (Drums
                  bleiben fest). Macht aus 47 Songs über 500 Tonart-Varianten gegen Overfitting!
                </p>
              </div>

              {/* 6. Optional Resume / Fine-Tune */}
              <div className="rounded-lg bg-[#14181f] border border-[#272f3b] overflow-hidden">
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={() => setResumeOpen((v) => !v)}
                  className="w-full px-3 py-2 flex items-center justify-between text-left hover:bg-[#1a2029] transition-colors disabled:opacity-50"
                >
                  <span className="font-medium text-[#cfd7e3] inline-flex items-center gap-1.5">
                    <RotateCcw className="w-3.5 h-3.5 text-[#5eb1e6]" />
                    Weitertrainieren / Fine-Tune (optional)
                  </span>
                  {resumeOpen ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#7f8a99]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#7f8a99]" />
                  )}
                </button>
                {resumeOpen && (
                  <div className="px-3 pb-3 pt-1.5 border-t border-[#232a35] space-y-2.5">
                    {allCheckpoints.length === 0 ? (
                      <p className="text-[11px] text-[#7d8898]">
                        Noch kein gespeicherter Checkpoint vorhanden. Nach dem ersten Lauf tauchen
                        hier <code>best.pt</code> und <code>latest.pt</code> auf.
                      </p>
                    ) : (
                      <>
                        <select
                          disabled={isRunning}
                          value={resumeCheckpoint}
                          onChange={(e) => setResumeCheckpoint(e.target.value)}
                          className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[11px] font-mono text-[#dce5f0]"
                        >
                          <option value="">— Neu von Null trainieren —</option>
                          {allCheckpoints.map((ck) => (
                            <option key={ck.path} value={ck.path}>
                              {ck.label}
                            </option>
                          ))}
                        </select>
                        {resumeCheckpoint && (
                          <div className="grid grid-cols-2 gap-1.5">
                            <button
                              type="button"
                              onClick={() => setResumeMode('resume')}
                              className={`p-2 rounded border text-left text-[11px] ${
                                resumeMode === 'resume'
                                  ? 'bg-[#213345] border-[#5eb1e6]/75 text-white'
                                  : 'bg-[#11151a] border-[#2a313d] text-[#939eae]'
                              }`}
                            >
                              <div className="font-semibold">Resume</div>
                              <div className="text-[10px] text-[#7e8a9a]">
                                Nahtlos weiterlernen
                              </div>
                            </button>
                            <button
                              type="button"
                              onClick={() => setResumeMode('finetune')}
                              className={`p-2 rounded border text-left text-[11px] ${
                                resumeMode === 'finetune'
                                  ? 'bg-[#213345] border-[#5eb1e6]/75 text-white'
                                  : 'bg-[#11151a] border-[#2a313d] text-[#939eae]'
                              }`}
                            >
                              <div className="font-semibold">Fine-Tune</div>
                              <div className="text-[10px] text-[#7e8a9a]">
                                Frischer Start ab Gewichten
                              </div>
                            </button>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}
              </div>

              {/* Start / Stop Button */}
              {isRunning ? (
                <button
                  type="button"
                  disabled={stopping}
                  onClick={() => void handleStopTraining()}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-xs font-semibold bg-rose-700 hover:bg-rose-600 disabled:opacity-50 text-white transition-colors"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  {stopping ? 'Stoppe & speichere Checkpoint…' : 'Sauber stoppen & speichern'}
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={submitting || !selectedSnapshot}
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-xs font-semibold bg-[#3675a3] hover:bg-[#4187ba] disabled:opacity-45 text-white transition-colors"
                >
                  {submitting ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Starte Training…
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5 fill-current" />
                      Training auf GPU starten
                    </>
                  )}
                </button>
              )}

              {actionError && (
                <div className="p-2.5 rounded bg-rose-950/40 border border-rose-700/50 text-rose-200 flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                  <span>{actionError}</span>
                </div>
              )}

              {actionMessage && !actionError && (
                <div className="p-2.5 rounded bg-emerald-950/40 border border-emerald-700/50 text-emerald-200 flex items-start gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>{actionMessage}</span>
                </div>
              )}
            </form>
          </aside>

          {/* RIGHT COLUMN: Live Metrics, Loss Curve, Logs & Run History */}
          <section className="flex-1 overflow-y-auto p-4 space-y-4 min-w-0">
            {/* Displayed Run Banner & Progress */}
            <div className="p-4 rounded-lg bg-[#1c2026] border border-[#2a303b] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  <h3 className="text-sm font-semibold text-white truncate">
                    {displayedRunName ? `Lauf: ${displayedRunName}` : 'Noch kein Trainingslauf ausgewählt'}
                  </h3>
                  {displayedConfig && (
                    <span className="px-2 py-0.5 rounded bg-[#232b36] border border-[#323e4d] font-mono text-[10.5px] text-[#8dc8f2]">
                      {displayedConfig.snapshot_name} · {displayedConfig.preset}
                    </span>
                  )}
                </div>
                {displayedStatus && (
                  <span className={`px-2 py-0.5 rounded text-[11px] font-medium border ${badge.cls}`}>
                    {badge.label}
                  </span>
                )}
              </div>

              {/* Progress Bar */}
              {displayedStatus && (
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] font-mono text-[#94a0b2]">
                    <span>
                      Step {formatNumberDe(displayedStatus.step ?? 0)} /{' '}
                      {formatNumberDe(displayedStatus.total_steps ?? 0)} ({progressPct}%)
                    </span>
                    <span>
                      Laufzeit {formatDurationShort(displayedStatus.elapsed_sec)} · Restzeit{' '}
                      {displayedStatus.state === 'running'
                        ? formatDurationShort(displayedStatus.eta_sec)
                        : '0:00'}
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-[#111419] overflow-hidden border border-[#252c37]">
                    <div
                      className={`h-full transition-all duration-300 ${
                        displayedStatus.state === 'failed'
                          ? 'bg-rose-500'
                          : displayedStatus.state === 'completed'
                          ? 'bg-emerald-500'
                          : 'bg-[#4ea1d3]'
                      }`}
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                </div>
              )}

              {/* 4 Live KPI Cards */}
              <div className="grid grid-cols-2 xl:grid-cols-4 gap-2.5">
                <div className="p-2.5 rounded bg-[#14181e] border border-[#252c37]">
                  <div className="text-[11px] text-[#828e9f]">Train Loss</div>
                  <div className="text-lg font-mono font-semibold text-[#7cc4f0] tabular-nums mt-0.5">
                    {displayedStatus?.train_loss !== null && displayedStatus?.train_loss !== undefined
                      ? displayedStatus.train_loss.toFixed(4)
                      : '–'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#14181e] border border-[#252c37]">
                  <div className="text-[11px] text-[#828e9f]">Bester Val Loss (best.pt)</div>
                  <div className="text-lg font-mono font-semibold text-emerald-300 tabular-nums mt-0.5">
                    {displayedStatus?.best_val_loss !== null &&
                    displayedStatus?.best_val_loss !== undefined
                      ? displayedStatus.best_val_loss.toFixed(4)
                      : '–'}
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#14181e] border border-[#252c37]">
                  <div className="text-[11px] text-[#828e9f]">
                    Durchsatz{displayedStatus?.fill_ratio_pct ? ` · Füllgrad ${displayedStatus.fill_ratio_pct.toFixed(0)}%` : ''}
                  </div>
                  <div className="text-lg font-mono font-semibold text-white tabular-nums mt-0.5">
                    {displayedStatus?.tokens_per_sec
                      ? `${formatNumberDe(displayedStatus.tokens_per_sec)}`
                      : '–'}
                    <span className="text-[10.5px] font-normal text-[#7f8a9a] ml-1">Tok/s</span>
                  </div>
                </div>
                <div className="p-2.5 rounded bg-[#14181e] border border-[#252c37]">
                  <div className="text-[11px] text-[#828e9f]">
                    Modell{displayedStatus?.epochs_seen !== undefined ? ` · Epoche ${displayedStatus.epochs_seen.toFixed(2)}` : ''}
                  </div>
                  <div className="text-lg font-mono font-semibold text-white tabular-nums mt-0.5">
                    {formatParams(displayedStatus?.param_count ?? 0)}
                    <span className="text-[10.5px] font-normal text-[#7f8a9a] ml-1">
                      {displayedStatus?.precision ?? ''}
                    </span>
                  </div>
                </div>
              </div>

              {displayedStatus?.error && (
                <div className="p-2.5 rounded bg-rose-950/40 border border-rose-700/50 text-xs text-rose-200">
                  <strong>Fehler:</strong> {displayedStatus.error}
                </div>
              )}

              {/* Loss Curve */}
              <LossChart metrics={displayedMetrics} />

              {/* Compact Educational Guide for Reading the Curve */}
              <div className="p-3 rounded-lg bg-[#141a22] border border-[#263547] text-[11.5px] text-[#b4c7dc] flex items-start gap-2.5">
                <Info className="w-4 h-4 text-[#5eb1e6] shrink-0 mt-0.5" />
                <div className="space-y-1 leading-relaxed">
                  <div className="font-semibold text-[#dceaf7]">
                    Kurz erklärt — wie lese ich die Loss-Kurve?
                  </div>
                  <p>
                    Am Start liegt der Loss bei ~<strong>6,2</strong> (reines Raten aus 522 Tokens).
                    Solange <strong>Train- und Val-Loss gemeinsam fallen</strong>, lernt das Modell
                    echte Musik-Struktur (Takte, Akkorde, Rhythmus). Steigt der grüne{' '}
                    <strong>Val-Loss</strong> irgendwann wieder, während der blaue weiter fällt,
                    beginnt <strong>Overfitting</strong> — kein Problem, denn{' '}
                    <code className="text-emerald-300">best.pt</code> wird automatisch immer am
                    tiefsten Val-Loss gesichert!
                  </p>
                </div>
              </div>
            </div>

            {/* Live Training Log */}
            <div className="rounded-lg bg-[#1c2026] border border-[#2a303b] overflow-hidden">
              <button
                type="button"
                onClick={() => setLogsExpanded((v) => !v)}
                className="w-full px-3.5 py-2 bg-[#181c22] border-b border-[#292f38] flex items-center justify-between text-xs font-semibold text-[#dce4ef]"
              >
                <span className="inline-flex items-center gap-1.5">
                  <Terminal className="w-3.5 h-3.5 text-[#5eb1e6]" />
                  Trainings-Log ({displayedLogs.length} Zeilen)
                </span>
                {logsExpanded ? (
                  <ChevronDown className="w-4 h-4 text-[#828d9e]" />
                ) : (
                  <ChevronRight className="w-4 h-4 text-[#828d9e]" />
                )}
              </button>
              {logsExpanded && (
                <pre className="p-3 bg-[#101318] text-[11px] font-mono text-[#c5d1e0] max-h-44 overflow-y-auto whitespace-pre-wrap leading-relaxed">
                  {displayedLogs.length > 0
                    ? displayedLogs.join('\n')
                    : 'Noch keine Log-Ausgaben vorhanden.'}
                </pre>
              )}
            </div>

            {/* Saved Runs & Checkpoints History */}
            <div className="rounded-lg bg-[#1c2026] border border-[#2a303b] overflow-hidden">
              <div className="px-3.5 py-2.5 bg-[#181c22] border-b border-[#292f38] flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[#e2e8f0] flex items-center gap-1.5">
                  <History className="w-3.5 h-3.5 text-[#5eb1e6]" />
                  <span>Gespeicherte Runs &amp; Checkpoints ({runs.length})</span>
                </div>
                <span className="text-[11px] font-mono text-[#7c8798] flex items-center gap-1 truncate">
                  <FolderOpen className="w-3 h-3 shrink-0" />
                  {modelsDir}
                </span>
              </div>

              {runs.length === 0 ? (
                <div className="p-6 text-center text-xs text-[#7e8a9a]">
                  Noch keine Trainingsläufe gespeichert. Starte links deinen ersten Testlauf auf{' '}
                  <code>{selectedSnapshot || 'deinem Snapshot'}</code>!
                </div>
              ) : (
                <div className="divide-y divide-[#252b34]">
                  {runs.map((run) => {
                    const rb = stateBadge(run.is_active ? 'running' : run.status.state);
                    const isSelected = displayedRunName === run.run_name;
                    return (
                      <div
                        key={run.run_name}
                        onClick={() => void loadRunDetail(run.run_name)}
                        className={`px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3 cursor-pointer transition-colors text-xs ${
                          isSelected ? 'bg-[#213142]' : 'hover:bg-[#222730]'
                        }`}
                      >
                        <div className="min-w-0 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-semibold text-white">
                              {run.run_name}
                            </span>
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] font-medium border ${rb.cls}`}
                            >
                              {rb.label}
                            </span>
                            <span className="text-[11px] font-mono text-[#8eb8d9]">
                              {run.config.snapshot_name} · {run.config.preset}
                            </span>
                          </div>
                          <div className="text-[11px] text-[#95a1b2] font-mono flex flex-wrap items-center gap-3">
                            <span>
                              Step {formatNumberDe(run.status.step ?? 0)} /{' '}
                              {formatNumberDe(run.status.total_steps ?? run.config.max_steps)}
                            </span>
                            <span>
                              Train:{' '}
                              {run.status.train_loss != null ? run.status.train_loss.toFixed(3) : '–'}
                            </span>
                            <span className="text-emerald-300">
                              Best Val:{' '}
                              {run.status.best_val_loss != null
                                ? run.status.best_val_loss.toFixed(3)
                                : '–'}
                            </span>
                            {run.checkpoints.length > 0 && (
                              <span className="inline-flex items-center gap-1 text-[#828e9f]">
                                <HardDrive className="w-3 h-3" />
                                {run.checkpoints
                                  .map((c) => `${c.filename} (${formatBytesDe(c.size_bytes)})`)
                                  .join(' · ')}
                              </span>
                            )}
                          </div>
                        </div>

                        <div
                          className="flex items-center gap-1.5 shrink-0"
                          onClick={(e) => e.stopPropagation()}
                        >
                          {!isRunning && run.checkpoints.length > 0 && (
                            <button
                              type="button"
                              onClick={() => handlePrepareResume(run)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium bg-[#223447] hover:bg-[#2b425a] border border-[#4ea1d3]/60 text-[#dceeff] transition-colors"
                              title="Ab letztem Checkpoint weitertrainieren"
                            >
                              <RotateCcw className="w-3 h-3" />
                              Weitertrainieren
                            </button>
                          )}
                          {!run.is_active && (
                            <button
                              type="button"
                              onClick={() => void handleDeleteRun(run.run_name)}
                              className="p-1.5 rounded text-[#828d9e] hover:text-rose-400 hover:bg-[#2a303a] transition-colors"
                              title={`Run „${run.run_name}“ löschen`}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
