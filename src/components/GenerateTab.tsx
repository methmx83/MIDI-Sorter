import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FolderOpen,
  History,
  Info,
  Layers,
  Lock,
  Music,
  RefreshCw,
  Sliders,
  Sparkles,
  Terminal,
  Trash2,
  Volume2,
  VolumeX,
  Wand2,
} from 'lucide-react';
import type { MidiFileEntry } from '../types/midi';
import type { GenerateOptionsResponse, GeneratedMidiItem } from '../types/ml';
import { downloadMidiBuffer } from '../utils/fileSystem';
import { parseMidiBuffer } from '../utils/midiParser';
import type { MidiChannelRouting, MidiPlaybackState } from '../utils/midiPlayer';
import {
  deleteGeneratedMidiFile,
  fetchGenerateOptions,
  fetchGeneratedMidiBuffer,
  generateMidiFromModel,
} from '../utils/mlApi';
import { MidiPianoRoll } from './MidiPianoRoll';

const BACKEND_START_CMD =
  'call Z:\\Coding\\miniconda3\\Scripts\\activate.bat && call conda activate MIDI-Sorter_env && uvicorn ml.server:app --host 127.0.0.1 --port 8765';

const PITCH_RANGE_OPTIONS = [
  { pitch: 24, label: 'C1 (sehr tief)' },
  { pitch: 36, label: 'C2 (Bass / Cello)' },
  { pitch: 48, label: 'C3 (tief-Mitte)' },
  { pitch: 60, label: 'C4 (Mitte)' },
  { pitch: 72, label: 'C5 (hoch)' },
  { pitch: 84, label: 'C6 (sehr hoch)' },
  { pitch: 96, label: 'C7 (Piccolo)' },
];

interface GenerateTabProps {
  previewEntry: MidiFileEntry | null;
  onChangePreviewEntry: (entry: MidiFileEntry | null) => void;
  playback: MidiPlaybackState;
  autoPlay: boolean;
  onToggleAutoPlay: () => void;
  onPlayPause: () => void;
  onSeek: (sec: number) => void;
  onVolumeChange: (vol: number) => void;
  onTempoChange: (bpm: number | null) => void;
  onSelectMidiOutput: (id: string | null) => void;
  onRefreshMidiOutputs: () => void;
  onChangeMidiChannelRouting: (routing: MidiChannelRouting) => void;
  onMidiPanic: () => void;
  onLoadSoundFont: (file: File) => void;
  onUnloadSoundFont: () => void;
  onSelectSoundFontSource: (id: string) => void;
  onRefreshSoundFontLibrary: () => void;
  onSelectSf2Preset: (id: string | null) => void;
  onToggleReverb: () => void;
  onToggleTrackMute: (trackIndex: number) => void;
  onToggleTrackSolo: (trackIndex: number) => void;
  onClearTrackMuteSolo: () => void;
  onJumpToTrainingTab?: () => void;
}

const NOOP_ASYNC = async () => {};
const NOOP_SMART_TRIM = async () => null;

function nearestTempoToken(bpm: number): string {
  const clamped = Math.max(40, Math.min(200, bpm));
  const rounded = Math.round(clamped / 5) * 5;
  return `TEMPO_${rounded}`;
}

export const GenerateTab: React.FC<GenerateTabProps> = ({
  previewEntry,
  onChangePreviewEntry,
  playback,
  autoPlay,
  onToggleAutoPlay,
  onPlayPause,
  onSeek,
  onVolumeChange,
  onTempoChange,
  onSelectMidiOutput,
  onRefreshMidiOutputs,
  onChangeMidiChannelRouting,
  onMidiPanic,
  onLoadSoundFont,
  onUnloadSoundFont,
  onSelectSoundFontSource,
  onRefreshSoundFontLibrary,
  onSelectSf2Preset,
  onToggleReverb,
  onToggleTrackMute,
  onToggleTrackSolo,
  onClearTrackMuteSolo,
  onJumpToTrainingTab,
}) => {
  const [data, setData] = useState<GenerateOptionsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [offline, setOffline] = useState<boolean>(false);
  const [copiedCmd, setCopiedCmd] = useState<boolean>(false);

  // 1. Modell & Besetzung
  const [checkpointPath, setCheckpointPath] = useState<string>('');
  const [arrangementMode, setArrangementMode] = useState<'single' | 'custom' | 'full'>('single');
  const [voiceFocus, setVoiceFocus] = useState<string>('VOICE_STRINGS_LONG');
  const [customVoices, setCustomVoices] = useState<string[]>([
    'VOICE_STRINGS_LONG',
    'VOICE_STRINGS_SHORT',
    'VOICE_KEYS_PIANO',
  ]);
  const [playMode, setPlayMode] = useState<'poly' | 'mono'>('poly');

  // 2. Trigger-Prompt Tokens
  const [genreToken, setGenreToken] = useState<string>('GENRE_ORCHESTRAL');
  const [moodTokens, setMoodTokens] = useState<string[]>(['MOOD_DARK', 'MOOD_EPIC']);
  const [keyToken, setKeyToken] = useState<string>('KEY_D_MIN');
  const [tempoBpm, setTempoBpm] = useState<number>(100);
  const [timeSigToken, setTimeSigToken] = useState<string>('TIMESIG_4_4');
  const [sectionToken, setSectionToken] = useState<string>('SECTION_INTRO');

  // 3. Musikalische Leitplanken
  const [scaleLock, setScaleLock] = useState<boolean>(true);
  const [minPitch, setMinPitch] = useState<number>(36); // C2
  const [maxPitch, setMaxPitch] = useState<number>(84); // C6

  // 4. Optionaler Start-Seed aus eigenem Song
  const [seedPanelOpen, setSeedPanelOpen] = useState<boolean>(false);
  const [seedMidiPath, setSeedMidiPath] = useState<string>('');
  const [seedBars, setSeedBars] = useState<number>(4);

  // 5. Sampling-Parameter
  const [targetBars, setTargetBars] = useState<number>(12);
  const [temperature, setTemperature] = useState<number>(0.90);
  const [topP, setTopP] = useState<number>(0.92);
  const [topK, setTopK] = useState<number>(48);
  const [repetitionPenalty, setRepetitionPenalty] = useState<number>(1.08);
  const [seedText, setSeedText] = useState<string>('');
  const [advancedSamplingOpen, setAdvancedSamplingOpen] = useState<boolean>(false);

  const [generating, setGenerating] = useState<boolean>(false);
  const [loadingMidi, setLoadingMidi] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeGenMeta, setActiveGenMeta] = useState<GeneratedMidiItem | null>(null);

  const loadMidiIntoPianoRoll = useCallback(
    async (item: GeneratedMidiItem) => {
      setLoadingMidi(true);
      setErrorMsg(null);
      try {
        const buf = await fetchGeneratedMidiBuffer(item.filename);
        const parsed = parseMidiBuffer(buf);
        const entry: MidiFileEntry = {
          id: `gen:${item.filename}`,
          name: item.filename,
          relativePath: item.filename,
          folderPath: 'evaluation',
          sizeBytes: buf.byteLength,
          lastModified: Date.now(),
          parsed,
          triage: 'pending',
          originalBuffer: buf,
        };
        setActiveGenMeta(item);
        onChangePreviewEntry(entry);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'MIDI konnte nicht geladen werden.');
      } finally {
        setLoadingMidi(false);
      }
    },
    [onChangePreviewEntry]
  );

  const checkpoints = useMemo(() => {
    if (!data) return [];
    const list: Array<{
      path: string;
      label: string;
      runName: string;
      kind: string;
    }> = [];
    for (const run of data.runs) {
      for (const ck of run.checkpoints) {
        list.push({
          path: ck.path,
          runName: run.run_name,
          kind: ck.kind,
          label: `${run.run_name} / ${ck.filename} (Val ${
            run.status.best_val_loss ? run.status.best_val_loss.toFixed(3) : '–'
          })`,
        });
      }
    }
    return list;
  }, [data]);

  const refreshOptions = useCallback(
    async (autoLoadLatest = false) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const res = await fetchGenerateOptions();
        setData(res);
        setOffline(false);

        const allCkpts: string[] = [];
        let firstBest = '';
        for (const r of res.runs) {
          for (const ck of r.checkpoints) {
            allCkpts.push(ck.path);
            if (!firstBest && ck.kind === 'best') firstBest = ck.path;
          }
        }
        setCheckpointPath((prev) => {
          if (prev && allCkpts.includes(prev)) return prev;
          return firstBest || allCkpts[0] || '';
        });

        if (autoLoadLatest && res.generated.length > 0 && !previewEntry) {
          void loadMidiIntoPianoRoll(res.generated[0]);
        }
      } catch {
        setOffline(true);
      } finally {
        setLoading(false);
      }
    },
    [previewEntry, loadMidiIntoPianoRoll]
  );

  useEffect(() => {
    void refreshOptions(true);
  }, [refreshOptions]);

  const toggleMood = (tok: string) => {
    setMoodTokens((prev) => {
      if (prev.includes(tok)) return prev.filter((m) => m !== tok);
      if (prev.length >= 3) return [...prev.slice(1), tok];
      return [...prev, tok];
    });
  };

  const toggleCustomVoice = (tok: string) => {
    setCustomVoices((prev) => {
      if (prev.includes(tok)) {
        return prev.length > 1 ? prev.filter((v) => v !== tok) : prev;
      }
      return [...prev, tok];
    });
  };

  // Live-Vorschau der exakten Start-Tokens, die das Modell gleich liest!
  const livePromptTokens = useMemo(() => {
    if (seedPanelOpen && seedMidiPath) {
      const songName = seedMidiPath.split(/[\\/]/).pop() ?? seedMidiPath;
      return [`[SEED: ${songName} · erste ${seedBars} Takte]`];
    }
    const toks: string[] = ['BOS', genreToken, ...moodTokens, keyToken, nearestTempoToken(tempoBpm), timeSigToken];
    if (sectionToken) toks.push(sectionToken);
    toks.push('BAR');
    if (arrangementMode === 'single') {
      toks.push('POS_0', voiceFocus);
    }
    return toks;
  }, [
    seedPanelOpen,
    seedMidiPath,
    seedBars,
    genreToken,
    moodTokens,
    keyToken,
    tempoBpm,
    timeSigToken,
    sectionToken,
    arrangementMode,
    voiceFocus,
  ]);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!checkpointPath) {
      setErrorMsg('Bitte zuerst im Trainings-Tab ein Modell trainieren.');
      return;
    }
    setGenerating(true);
    setErrorMsg(null);
    try {
      const parsedSeed = seedText.trim() !== '' ? Number(seedText.trim()) : null;
      const effectiveAllowedVoices =
        arrangementMode === 'single'
          ? [voiceFocus]
          : arrangementMode === 'custom'
          ? customVoices
          : null;

      const item = await generateMidiFromModel({
        checkpoint_path: checkpointPath,
        genre_token: genreToken,
        mood_tokens: moodTokens,
        key_token: keyToken,
        tempo_bpm: tempoBpm,
        time_signature_token: timeSigToken,
        section_token: sectionToken || null,
        allowed_voices: effectiveAllowedVoices,
        play_mode: arrangementMode === 'single' ? playMode : 'poly',
        min_pitch: minPitch,
        max_pitch: maxPitch,
        scale_lock: scaleLock,
        target_bars: targetBars,
        temperature,
        top_p: topP,
        top_k: topK,
        repetition_penalty: repetitionPenalty,
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? Math.round(parsedSeed) : null,
        seed_midi_path: seedPanelOpen && seedMidiPath ? seedMidiPath : null,
        seed_bars: seedBars,
      });
      await loadMidiIntoPianoRoll(item);
      await refreshOptions(false);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Generierung fehlgeschlagen.');
    } finally {
      setGenerating(false);
    }
  };

  const handleDeleteGenerated = async (filename: string) => {
    try {
      await deleteGeneratedMidiFile(filename);
      if (activeGenMeta?.filename === filename) {
        setActiveGenMeta(null);
        onChangePreviewEntry(null);
      }
      await refreshOptions(false);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Löschen fehlgeschlagen.');
    }
  };

  const handleDownloadActive = () => {
    if (!previewEntry?.originalBuffer) return;
    downloadMidiBuffer(previewEntry.name, previewEntry.originalBuffer);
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

  if (offline) {
    return (
      <div className="flex-1 flex items-center justify-center p-6 bg-[#16181c]">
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
                Starte <code>START-MIDI-SORTER.cmd</code> neu, damit das Backend die
                Generierungs-Routen lädt.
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
                {copiedCmd ? 'Kopiert' : 'Kopieren'}
              </button>
            </div>
            <pre className="text-[11.5px] font-mono text-[#d8e5f5] whitespace-pre-wrap break-all">
              {BACKEND_START_CMD}
            </pre>
          </div>
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => void refreshOptions(true)}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded text-xs font-medium bg-[#3675a3] hover:bg-[#4187ba] text-white"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Erneut verbinden
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col lg:flex-row min-h-0 bg-[#16181c] overflow-hidden">
      {/* LEFT COLUMN: Complete Transparent Controls & Generated History */}
      <aside className="w-full lg:w-[410px] xl:w-[435px] shrink-0 flex flex-col min-h-0 bg-[#181b21] border-b lg:border-b-0 lg:border-r border-[#292f38] overflow-y-auto">
        <form onSubmit={handleGenerate} className="p-4 space-y-3.5 text-xs border-b border-[#292f38]">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-1.5">
                <Wand2 className="w-4 h-4 text-[#5eb1e6]" />
                MIDI-Generator (Alle Steuer-Regler)
              </h2>
              <p className="text-[11px] text-[#8a94a4] mt-0.5">
                Kein Code nötig — jeder Schalter unten steuert direkt die echten Tokens &amp;
                Regeln des Modells.
              </p>
            </div>
            <button
              type="button"
              onClick={() => void refreshOptions(false)}
              className="p-1.5 rounded bg-[#212630] hover:bg-[#2a313e] border border-[#323b49] text-[#9aa5b5] hover:text-white shrink-0"
              title="Checkpoints & Liste aktualisieren"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            </button>
          </div>

          {/* 1. Checkpoint */}
          <div className="space-y-1">
            <label className="font-medium text-[#d4dce7] block">1. Modell-Checkpoint</label>
            {checkpoints.length === 0 ? (
              <div className="p-3 rounded bg-amber-950/35 border border-amber-700/50 text-amber-200 space-y-1.5">
                <p>Noch kein trainierter Checkpoint gefunden.</p>
                {onJumpToTrainingTab && (
                  <button
                    type="button"
                    onClick={onJumpToTrainingTab}
                    className="text-[#7cc4f0] hover:underline font-medium"
                  >
                    → Zum Training-Tab wechseln
                  </button>
                )}
              </div>
            ) : (
              <select
                value={checkpointPath}
                onChange={(e) => setCheckpointPath(e.target.value)}
                className="w-full px-2.5 py-2 rounded bg-[#12151a] border border-[#2f3744] font-mono text-[11.5px] text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3]"
              >
                {checkpoints.map((ck) => (
                  <option key={ck.path} value={ck.path}>
                    {ck.label}
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* 2. Besetzung & Spielweise */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <span className="font-medium text-[#d4dce7] block">2. Besetzung &amp; Spielweise</span>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: 'single', label: '1 Instrument', sub: 'Solo / Template' },
                  { id: 'custom', label: 'Kombi', sub: 'Eigene Stimmen' },
                  { id: 'full', label: 'Alle 13', sub: 'Voll-Arrangement' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setArrangementMode(opt.id)}
                  className={`p-2 rounded border text-left transition-colors ${
                    arrangementMode === opt.id
                      ? 'bg-[#213345] border-[#5eb1e6]/80 text-white'
                      : 'bg-[#11151b] border-[#29313d] text-[#939eae] hover:text-white'
                  }`}
                >
                  <div className="font-semibold text-[11px]">{opt.label}</div>
                  <div className="text-[9.5px] text-[#7e8a9a] truncate">{opt.sub}</div>
                </button>
              ))}
            </div>

            {arrangementMode === 'single' && (
              <div className="space-y-2">
                <select
                  value={voiceFocus}
                  onChange={(e) => setVoiceFocus(e.target.value)}
                  className="w-full px-2.5 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3]"
                >
                  {(data?.options.voices ?? []).map((v) => (
                    <option key={v.token} value={v.token}>
                      {v.label}
                    </option>
                  ))}
                </select>

                {voiceFocus !== 'VOICE_DRUMS_PERC' && (
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => setPlayMode('poly')}
                      className={`px-2 py-1.5 rounded border text-[11px] font-medium transition-colors ${
                        playMode === 'poly'
                          ? 'bg-[#21364b] border-[#5eb1e6]/80 text-white'
                          : 'bg-[#11151b] border-[#29313d] text-[#8f9baa] hover:text-white'
                      }`}
                    >
                      Polyphon (Akkorde)
                    </button>
                    <button
                      type="button"
                      onClick={() => setPlayMode('mono')}
                      className={`px-2 py-1.5 rounded border text-[11px] font-medium transition-colors ${
                        playMode === 'mono'
                          ? 'bg-[#21364b] border-[#5eb1e6]/80 text-white'
                          : 'bg-[#11151b] border-[#29313d] text-[#8f9baa] hover:text-white'
                      }`}
                    >
                      Monophon (Solo-Linie)
                    </button>
                  </div>
                )}
              </div>
            )}

            {arrangementMode === 'custom' && (
              <div className="space-y-1.5">
                <div className="text-[10.5px] text-[#8390a2]">
                  Wähle genau die Stimmen aus, die das Modell kombinieren darf ({customVoices.length}{' '}
                  aktiv):
                </div>
                <div className="flex flex-wrap gap-1">
                  {(data?.options.voices ?? []).map((v) => {
                    const active = customVoices.includes(v.token);
                    return (
                      <button
                        key={v.token}
                        type="button"
                        onClick={() => toggleCustomVoice(v.token)}
                        className={`px-2 py-0.5 rounded text-[10.5px] border transition-colors ${
                          active
                            ? 'bg-violet-950/75 border-violet-500/75 text-violet-100'
                            : 'bg-[#11151b] border-[#29313d] text-[#8490a1] hover:text-white'
                        }`}
                      >
                        {v.label.split('(')[0].trim()}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* 3. Trigger-Prompt (echte Modell-Tokens) */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <span className="font-medium text-[#d4dce7] block">
              3. Trigger-Prompt (Start-Tokens für das Modell)
            </span>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Genre</span>
                <select
                  disabled={seedPanelOpen && Boolean(seedMidiPath)}
                  value={genreToken}
                  onChange={(e) => setGenreToken(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  {(data?.options.genres ?? []).map((g) => (
                    <option key={g.token} value={g.token}>
                      {g.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Tonart</span>
                <select
                  disabled={seedPanelOpen && Boolean(seedMidiPath)}
                  value={keyToken}
                  onChange={(e) => setKeyToken(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  {(data?.options.keys ?? []).map((k) => (
                    <option key={k.token} value={k.token}>
                      {k.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Abschnitt (Energie)</span>
                <select
                  disabled={seedPanelOpen && Boolean(seedMidiPath)}
                  value={sectionToken}
                  onChange={(e) => setSectionToken(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  <option value="">Ohne Abschnitt</option>
                  {(data?.options.sections ?? []).map((s) => (
                    <option key={s.token} value={s.token}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Taktart</span>
                <select
                  disabled={seedPanelOpen && Boolean(seedMidiPath)}
                  value={timeSigToken}
                  onChange={(e) => setTimeSigToken(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  {(data?.options.time_signatures ?? []).map((ts) => (
                    <option key={ts.token} value={ts.token}>
                      {ts.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <label className="space-y-1 block">
              <div className="flex justify-between text-[11px]">
                <span className="text-[#9aa5b5]">Tempo</span>
                <span className="font-mono text-[#7cc4f0] font-semibold">{tempoBpm} BPM</span>
              </div>
              <input
                type="range"
                min={60}
                max={160}
                step={5}
                disabled={seedPanelOpen && Boolean(seedMidiPath)}
                value={tempoBpm}
                onChange={(e) => setTempoBpm(Number(e.target.value))}
                className="w-full accent-[#5eb1e6] cursor-pointer disabled:opacity-45"
              />
            </label>

            {/* All 18 Moods */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#9aa5b5]">Stimmung / Moods (max. 3)</span>
                <span className="text-[#768294]">{moodTokens.length}/3</span>
              </div>
              <div className="flex flex-wrap gap-1">
                {(data?.options.moods ?? []).map((m) => {
                  const active = moodTokens.includes(m.token);
                  return (
                    <button
                      key={m.token}
                      type="button"
                      disabled={seedPanelOpen && Boolean(seedMidiPath)}
                      onClick={() => toggleMood(m.token)}
                      className={`px-2 py-0.5 rounded text-[10.5px] border transition-colors disabled:opacity-45 ${
                        active
                          ? 'bg-[#21364b] border-[#5eb1e6]/80 text-white'
                          : 'bg-[#10141a] border-[#28303c] text-[#8d99a8] hover:text-white'
                      }`}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* 4. Musikalische Leitplanken (Scale Lock & Tonumfang) */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <span className="font-medium text-[#d4dce7] flex items-center gap-1.5">
              <Lock className="w-3.5 h-3.5 text-emerald-400" />
              4. Musikalische Leitplanken (Live-Filter)
            </span>

            <label className="flex items-start gap-2 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={scaleLock}
                onChange={(e) => setScaleLock(e.target.checked)}
                className="accent-emerald-400 mt-0.5"
              />
              <div>
                <div className="font-medium text-[#dce5f0]">
                  Tonleiter-Treue (Scale Lock) aktivieren
                </div>
                <div className="text-[10.5px] text-[#7e8a9a]">
                  Erlaubt nur Töne der gewählten Tonart (verhindert schräge „falsche“ Töne; zum
                  Vergleichen einfach an/aus schalten).
                </div>
              </div>
            </label>

            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Tiefste Note (Min)</span>
                <select
                  value={minPitch}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setMinPitch(v);
                    if (maxPitch < v + 12) setMaxPitch(Math.min(96, v + 24));
                  }}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[11px] text-[#e5ecf5]"
                >
                  {PITCH_RANGE_OPTIONS.slice(0, 5).map((opt) => (
                    <option key={opt.pitch} value={opt.pitch}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Höchste Note (Max)</span>
                <select
                  value={maxPitch}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setMaxPitch(v);
                    if (minPitch > v - 12) setMinPitch(Math.max(24, v - 24));
                  }}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[11px] text-[#e5ecf5]"
                >
                  {PITCH_RANGE_OPTIONS.slice(2).map((opt) => (
                    <option key={opt.pitch} value={opt.pitch}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          {/* 5. Optional: Bestehenden Song fortsetzen (Start-Seed) */}
          <div className="rounded-lg bg-[#14181f] border border-[#272f3b] overflow-hidden">
            <button
              type="button"
              onClick={() => setSeedPanelOpen((v) => !v)}
              className="w-full px-3 py-2 flex items-center justify-between text-left hover:bg-[#1a2029] transition-colors"
            >
              <span className="font-medium text-[#cfd7e3]">
                5. Optional: Eigenen Song als Start-Seed fortsetzen
              </span>
              {seedPanelOpen ? (
                <ChevronDown className="w-3.5 h-3.5 text-[#7f8a99]" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5 text-[#7f8a99]" />
              )}
            </button>
            {seedPanelOpen && (
              <div className="px-3 pb-3 pt-1.5 border-t border-[#232a35] space-y-2">
                <p className="text-[10.5px] text-[#7e8a9a]">
                  Das Modell liest die ersten Takte eines echten Songs und komponiert ab dort weiter.
                </p>
                <select
                  value={seedMidiPath}
                  onChange={(e) => setSeedMidiPath(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] font-mono text-[11px] text-[#dce5f0]"
                >
                  <option value="">— Aus dem Nichts generieren (Prompt nutzen) —</option>
                  {(data?.seed_songs ?? []).map((s) => (
                    <option key={s.path} value={s.path}>
                      {s.label}
                    </option>
                  ))}
                </select>
                {seedMidiPath && (
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="text-[#9aa5b5]">Übernommene Start-Takte</span>
                      <span className="font-mono text-[#7cc4f0] font-semibold">
                        {seedBars} Takte
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={8}
                      step={1}
                      value={seedBars}
                      onChange={(e) => setSeedBars(Number(e.target.value))}
                      className="w-full accent-[#5eb1e6] cursor-pointer"
                    />
                  </div>
                )}
              </div>
            )}
          </div>

          {/* 6. Länge & Sampling-Regler */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#d4dce7]">6. Länge</span>
                <span className="font-mono text-[#7cc4f0] font-semibold">{targetBars} Takte</span>
              </div>
              <input
                type="range"
                min={4}
                max={32}
                step={4}
                value={targetBars}
                onChange={(e) => setTargetBars(Number(e.target.value))}
                className="w-full accent-[#5eb1e6] cursor-pointer"
              />
            </div>

            <div className="space-y-1">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#d4dce7]">Temperatur (Kreativität)</span>
                <span className="font-mono text-[#7cc4f0] font-semibold">
                  {temperature.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.5}
                max={1.35}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-[#5eb1e6] cursor-pointer"
              />
              <p className="text-[10.5px] text-[#7c8798]">
                Niedrig (<code>0.7–0.85</code>) = ruhig &amp; harmonisch · Hoch (
                <code>1.0–1.2</code>) = wilder &amp; riskanter.
              </p>
            </div>

            {/* Erweiterte Sampling-Regler (Top-P, Top-K, Repetition Penalty, Seed) */}
            <button
              type="button"
              onClick={() => setAdvancedSamplingOpen((v) => !v)}
              className="w-full pt-1.5 border-t border-[#232a35] flex items-center justify-between text-[11px] text-[#8ec2ea] hover:text-white"
            >
              <span className="inline-flex items-center gap-1.5">
                <Sliders className="w-3 h-3" />
                Feintuning: Top-P ({topP.toFixed(2)}) · Top-K ({topK}) · Wiederholungs-Bremse (
                {repetitionPenalty.toFixed(2)})
              </span>
              {advancedSamplingOpen ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </button>

            {advancedSamplingOpen && (
              <div className="space-y-2.5 pt-1">
                <div className="space-y-0.5">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-[#a5b0c0]">Top-P (Nucleus-Filter)</span>
                    <span className="font-mono text-[#7cc4f0]">{topP.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.5}
                    max={1.0}
                    step={0.02}
                    value={topP}
                    onChange={(e) => setTopP(Number(e.target.value))}
                    className="w-full accent-[#5eb1e6] cursor-pointer"
                  />
                  <p className="text-[10px] text-[#788496]">
                    Schneidet unwahrscheinliche Ausreißer-Noten ab (Standard: 0.92).
                  </p>
                </div>

                <div className="space-y-0.5">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-[#a5b0c0]">Top-K (Max. Kandidaten)</span>
                    <span className="font-mono text-[#7cc4f0]">
                      {topK === 0 ? 'Aus' : `Top ${topK}`}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={4}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="w-full accent-[#5eb1e6] cursor-pointer"
                  />
                  <p className="text-[10px] text-[#788496]">
                    Lässt pro Schritt nur die K besten Ideen zu (kleiner = konservativer).
                  </p>
                </div>

                <div className="space-y-0.5">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-[#a5b0c0]">Wiederholungs-Bremse (Repetition Penalty)</span>
                    <span className="font-mono text-[#7cc4f0]">
                      {repetitionPenalty.toFixed(2)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={1.35}
                    step={0.02}
                    value={repetitionPenalty}
                    onChange={(e) => setRepetitionPenalty(Number(e.target.value))}
                    className="w-full accent-[#5eb1e6] cursor-pointer"
                  />
                  <p className="text-[10px] text-[#788496]">
                    Bremst hängende Einzelnoten sanft aus (1.00 = aus, 1.08–1.16 = abwechslungsreicher).
                  </p>
                </div>

                <label className="flex items-center justify-between gap-2 pt-0.5">
                  <span className="text-[11px] text-[#a5b0c0]">Seed (feste Zufallszahl)</span>
                  <input
                    type="text"
                    value={seedText}
                    onChange={(e) => setSeedText(e.target.value)}
                    placeholder="Zufällig"
                    className="w-24 px-2 py-1 rounded bg-[#101318] border border-[#2e3643] font-mono text-[11px] text-[#dce5f0]"
                  />
                </label>
              </div>
            )}
          </div>

          {/* LIVE TRANSPARENT TOKEN-PROMPT PREVIEW */}
          <div className="p-2.5 rounded-lg bg-[#10141a] border border-[#243447] space-y-1.5">
            <div className="text-[10.5px] font-medium text-[#8ec2ea] flex items-center justify-between">
              <span>Live-Vorschau: Exakte Eingabe ans Modell</span>
              <span className="font-mono text-[10px] text-[#6d8299]">
                {scaleLock ? 'Scale-Lock AN' : 'Freie Chromatik'}
              </span>
            </div>
            <div className="flex flex-wrap gap-1">
              {livePromptTokens.map((tok, i) => (
                <span
                  key={`${tok}-${i}`}
                  className="px-1.5 py-0.5 rounded bg-sky-950/75 border border-sky-700/50 font-mono text-[10px] text-sky-200"
                >
                  {tok}
                </span>
              ))}
            </div>
          </div>

          <button
            type="submit"
            disabled={generating || !checkpointPath}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded text-xs font-semibold bg-[#3675a3] hover:bg-[#4187ba] disabled:opacity-45 text-white transition-colors"
          >
            {generating ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                Komponiere auf RTX 5090…
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                Neue MIDI generieren
              </>
            )}
          </button>

          {errorMsg && (
            <div className="p-2.5 rounded bg-rose-950/40 border border-rose-700/50 text-rose-200 flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{errorMsg}</span>
            </div>
          )}
        </form>

        {/* Generated MIDIs History (evaluation/) */}
        <div className="p-4 space-y-2.5 text-xs flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-[#dce4ef] flex items-center gap-1.5">
              <History className="w-3.5 h-3.5 text-[#5eb1e6]" />
              Generierte Ideen ({data?.generated.length ?? 0})
            </span>
            {data?.evaluation_dir && (
              <span
                className="text-[10.5px] font-mono text-[#768294] truncate max-w-[175px]"
                title={data.evaluation_dir}
              >
                <FolderOpen className="w-3 h-3 inline mr-1" />
                evaluation\
              </span>
            )}
          </div>

          {!data || data.generated.length === 0 ? (
            <div className="p-4 rounded-lg bg-[#14181e] border border-[#252c37] text-center text-[#7c8798]">
              Noch keine MIDI generiert. Klick oben auf „Neue MIDI generieren“!
            </div>
          ) : (
            <div className="space-y-1.5">
              {data.generated.map((item) => {
                const isSel = activeGenMeta?.filename === item.filename;
                return (
                  <div
                    key={item.filename}
                    onClick={() => void loadMidiIntoPianoRoll(item)}
                    className={`p-2.5 rounded-lg border cursor-pointer transition-colors flex items-center justify-between gap-2 ${
                      isSel
                        ? 'bg-[#213346] border-[#5eb1e6]/75 text-white'
                        : 'bg-[#14181e] border-[#262d38] text-[#cfd7e3] hover:bg-[#1c2129]'
                    }`}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="font-mono text-[11px] font-medium truncate">
                        {item.filename}
                      </div>
                      <div className="text-[10.5px] text-[#8d98a9] flex flex-wrap items-center gap-2">
                        <span>
                          {item.run_name}/{item.checkpoint_name}
                        </span>
                        <span>·</span>
                        <span>
                          {item.stats.bars ?? '?'} T. · {item.stats.total_notes ?? '?'} Noten ·{' '}
                          {item.stats.track_count ?? '?'} Spur
                          {(item.stats.track_count ?? 0) === 1 ? '' : 'en'}
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteGenerated(item.filename);
                      }}
                      className="p-1 rounded text-[#7f8a9a] hover:text-rose-400 hover:bg-[#272e39] shrink-0"
                      title="Generierte MIDI löschen"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </aside>

      {/* RIGHT COLUMN: Live Piano-Roll + Track Mute/Solo + SF2 Player */}
      <section className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
        {/* Compact Prompt & Metadata Strip above Piano Roll */}
        {activeGenMeta && (
          <div className="px-4 py-2 bg-[#181c22] border-b border-[#292f38] flex flex-wrap items-center justify-between gap-2 text-xs shrink-0">
            <div className="flex flex-wrap items-center gap-1.5 min-w-0">
              <span className="font-semibold text-white mr-1">
                {activeGenMeta.run_name} / {activeGenMeta.checkpoint_name}
              </span>
              {(activeGenMeta.header_tokens ?? [])
                .filter((t) => t !== 'BOS')
                .map((tok, i) => (
                  <span
                    key={`${tok}-${i}`}
                    className="px-1.5 py-0.5 rounded bg-sky-950/70 border border-sky-700/50 font-mono text-[10.5px] text-sky-200"
                  >
                    {tok}
                  </span>
                ))}
              {activeGenMeta.prompt.scale_lock && (
                <span className="px-1.5 py-0.5 rounded bg-emerald-950/70 border border-emerald-700/50 font-mono text-[10px] text-emerald-200">
                  Scale-Lock
                </span>
              )}
              {activeGenMeta.prompt.play_mode === 'mono' && (
                <span className="px-1.5 py-0.5 rounded bg-violet-950/70 border border-violet-700/50 font-mono text-[10px] text-violet-200">
                  Mono
                </span>
              )}
              {activeGenMeta.stats.generation_time_sec !== undefined && (
                <span className="text-[11px] font-mono text-[#8894a6] ml-1">
                  · {activeGenMeta.stats.generation_time_sec}s · Temp{' '}
                  {activeGenMeta.sampling.temperature}
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={handleDownloadActive}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium bg-[#253546] hover:bg-[#2f445a] border border-[#4ea1d3]/60 text-[#dceeff] shrink-0"
            >
              <Download className="w-3.5 h-3.5" />
              .mid speichern
            </button>
          </div>
        )}

        {/* Interactive 1-Click Track Mute/Solo Strip */}
        {previewEntry?.parsed &&
          previewEntry.parsed.tracks.filter((t) => t.noteCount > 0).length > 0 && (
            <div className="px-4 py-2 bg-[#151920] border-b border-[#272e39] flex flex-wrap items-center gap-1.5 text-[11px] shrink-0">
              <span className="inline-flex items-center gap-1 text-[#8490a1] font-medium mr-1">
                <Layers className="w-3.5 h-3.5 text-[#5eb1e6]" />
                Spuren:
              </span>
              {previewEntry.parsed.tracks
                .filter((t) => t.noteCount > 0)
                .map((tr) => {
                  const isMuted = playback.mutedTracks.has(tr.index);
                  const isSolo = playback.soloTracks.has(tr.index);
                  const isSilenced = isMuted || (playback.soloTracks.size > 0 && !isSolo);
                  return (
                    <div
                      key={tr.index}
                      className={`inline-flex items-center rounded border overflow-hidden transition-colors ${
                        isSolo
                          ? 'bg-amber-950/60 border-amber-500/70 text-amber-100'
                          : isSilenced
                          ? 'bg-[#12151a] border-[#262d38] text-[#647082]'
                          : 'bg-[#1d2430] border-[#313c4d] text-[#dce6f2]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => onToggleTrackMute(tr.index)}
                        className="inline-flex items-center gap-1 px-2 py-0.5 hover:bg-white/5 transition-colors"
                        title={
                          isMuted
                            ? `„${tr.name}“ wieder einschalten`
                            : `„${tr.name}“ stummschalten (Mute)`
                        }
                      >
                        {isMuted ? (
                          <VolumeX className="w-3 h-3 text-rose-400 shrink-0" />
                        ) : (
                          <Volume2 className="w-3 h-3 text-[#5eb1e6] shrink-0" />
                        )}
                        <span className={isMuted ? 'line-through' : ''}>{tr.name}</span>
                        <span className="font-mono text-[10px] opacity-70">({tr.noteCount})</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onToggleTrackSolo(tr.index)}
                        className={`px-1.5 py-0.5 border-l border-white/10 font-mono text-[10px] font-bold transition-colors ${
                          isSolo
                            ? 'bg-amber-500/30 text-amber-200'
                            : 'text-[#8490a1] hover:text-amber-200 hover:bg-white/5'
                        }`}
                        title={`Nur „${tr.name}“ anhören (Solo)`}
                      >
                        S
                      </button>
                    </div>
                  );
                })}

              {(playback.mutedTracks.size > 0 || playback.soloTracks.size > 0) && (
                <button
                  type="button"
                  onClick={onClearTrackMuteSolo}
                  className="ml-auto px-2 py-0.5 rounded text-[10.5px] bg-[#232a35] hover:bg-[#2d3644] text-[#9ecbf0] border border-[#344052]"
                >
                  Alle an
                </button>
              )}
            </div>
          )}

        {loadingMidi ? (
          <div className="flex-1 flex items-center justify-center text-xs text-[#8d98a9] gap-2">
            <RefreshCw className="w-4 h-4 animate-spin text-[#5eb1e6]" />
            Lade generierte MIDI in die Piano-Roll…
          </div>
        ) : previewEntry ? (
          <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
            <MidiPianoRoll
              entry={previewEntry}
              playback={playback}
              autoPlay={autoPlay}
              onToggleAutoPlay={onToggleAutoPlay}
              onPlayPause={onPlayPause}
              onSeek={onSeek}
              onVolumeChange={onVolumeChange}
              onTempoChange={onTempoChange}
              onSelectMidiOutput={onSelectMidiOutput}
              onRefreshMidiOutputs={onRefreshMidiOutputs}
              onChangeMidiChannelRouting={onChangeMidiChannelRouting}
              onMidiPanic={onMidiPanic}
              onLoadSoundFont={onLoadSoundFont}
              onUnloadSoundFont={onUnloadSoundFont}
              onSelectSoundFontSource={onSelectSoundFontSource}
              onRefreshSoundFontLibrary={onRefreshSoundFontLibrary}
              onSelectSf2Preset={onSelectSf2Preset}
              onToggleReverb={onToggleReverb}
              onTriage={() => {}}
              canWriteToDisk={false}
              protectOriginals={true}
              onTrimMidi={NOOP_ASYNC}
              onRestoreOriginalMidi={NOOP_ASYNC}
              onSaveTrimmedCopy={NOOP_ASYNC}
              onOverwriteOriginal={NOOP_ASYNC}
              onDownloadTrimmed={handleDownloadActive}
              renameTrigger={0}
              onRenameMidi={NOOP_ASYNC}
              onAnalyzeSmartTrim={NOOP_SMART_TRIM}
            />
          </div>
        ) : (
          <div className="flex-1 flex items-center justify-center p-8 text-center">
            <div className="max-w-md space-y-3">
              <div className="mx-auto w-12 h-12 rounded-lg bg-[#202630] border border-[#303948] flex items-center justify-center">
                <Music className="w-6 h-6 text-[#5eb1e6]" />
              </div>
              <h3 className="text-base font-semibold text-white">
                Bereit für deine nächste KI-Idee
              </h3>
              <p className="text-xs text-[#8e98a8] leading-relaxed">
                Stell links Besetzung, Tonart, Abschnitt &amp; Leitplanken ein — in der{' '}
                <strong>Live-Vorschau</strong> siehst du genau, welche Tokens dein Modell bekommt.
              </p>
              <div className="p-3 rounded-lg bg-[#141a22] border border-[#253445] text-[11px] text-[#9eb4cc] flex items-start gap-2 text-left">
                <Info className="w-4 h-4 text-[#5eb1e6] shrink-0 mt-0.5" />
                <span>
                  Tipp: Probier mal <strong>1 Instrument → Streicher (Lang) → Monophon</strong> mit{' '}
                  <strong>Scale Lock AN</strong> — direkt eine saubere Solo-Melodie für dein
                  DAW-Template!
                </span>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
