import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
  Upload,
  Volume2,
  VolumeX,
  Wand2,
  X,
} from 'lucide-react';
import type { MidiFileEntry } from '../types/midi';
import type {
  GenerateOptionsResponse,
  GeneratedMidiItem,
  GeneratorDrumsMode,
  GeneratorPlayMode,
  GeneratorSeedMode,
  UploadedSeedMidiInfo,
} from '../types/ml';
import { downloadMidiBuffer } from '../utils/fileSystem';
import { parseMidiBuffer } from '../utils/midiParser';
import type { MidiChannelRouting, MidiPlaybackState } from '../utils/midiPlayer';
import {
  deleteGeneratedMidiFile,
  fetchGenerateOptions,
  fetchGeneratedMidiBuffer,
  generateMidiFromModel,
  uploadSeedMidi,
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

interface QuickPreset {
  id: string;
  label: string;
  sub: string;
  arrangementMode: 'single' | 'custom' | 'full';
  voiceFocus?: string;
  customVoices?: string[];
  playMode: GeneratorPlayMode;
  includeDrums?: GeneratorDrumsMode;
  typeToken: string;
  tierToken: string;
  genreToken: string;
  moodTokens: string[];
  tempoBpm: number;
  targetBars: number;
  minPitch?: number;
  maxPitch?: number;
}

const QUICK_PRESETS: QuickPreset[] = [
  {
    id: 'trap_kit',
    label: 'Trap Mehrspur-Kit',
    sub: 'Auto-Kit inkl. Drums',
    arrangementMode: 'full',
    playMode: 'poly',
    includeDrums: 'yes',
    typeToken: 'TYPE_KIT_ARRANGEMENT',
    tierToken: 'TIER_CURATED',
    genreToken: 'GENRE_TRAP',
    moodTokens: [],
    tempoBpm: 135,
    targetBars: 8,
    minPitch: 24,
    maxPitch: 84,
  },
  {
    id: 'cinematic_kit',
    label: 'Cinematic Kit',
    sub: 'Auto-Mehrspur-Arrangement',
    arrangementMode: 'full',
    playMode: 'poly',
    includeDrums: 'auto',
    typeToken: 'TYPE_KIT_ARRANGEMENT',
    tierToken: 'TIER_CURATED',
    genreToken: 'GENRE_CINEMATIC',
    moodTokens: [],
    tempoBpm: 100,
    targetBars: 12,
    minPitch: 24,
    maxPitch: 84,
  },
  {
    id: 'orchestral_combo',
    label: 'Orchester-Skizze',
    sub: 'Strings + Brass + Bass',
    arrangementMode: 'custom',
    customVoices: ['VOICE_STRINGS_SHORT', 'VOICE_STRINGS_LONG', 'VOICE_BRASS_LONG', 'VOICE_BASS'],
    playMode: 'poly',
    includeDrums: 'no',
    typeToken: 'TYPE_SYMPHONY',
    tierToken: 'TIER_LIBRARY',
    genreToken: 'GENRE_ORCHESTRAL',
    moodTokens: [],
    tempoBpm: 95,
    targetBars: 12,
    minPitch: 24,
    maxPitch: 84,
  },
  {
    id: 'trap_melody',
    label: 'Trap Melodie + Akkorde',
    sub: 'Bewegtes Piano-Muster',
    arrangementMode: 'single',
    voiceFocus: 'VOICE_KEYS_PIANO',
    playMode: 'melodic',
    typeToken: 'TYPE_MELODY_LOOP',
    tierToken: 'TIER_LIBRARY',
    genreToken: 'GENRE_TRAP',
    moodTokens: [],
    tempoBpm: 130,
    targetBars: 8,
    minPitch: 36,
    maxPitch: 84,
  },
  {
    id: 'solo_lead',
    label: 'Solo-Melodie',
    sub: 'Singende Lead-Linie',
    arrangementMode: 'single',
    voiceFocus: 'VOICE_STRINGS_LONG',
    playMode: 'mono',
    typeToken: 'TYPE_MELODY_LOOP',
    tierToken: 'TIER_LIBRARY',
    genreToken: 'GENRE_HIP_HOP',
    moodTokens: [],
    tempoBpm: 95,
    targetBars: 8,
    minPitch: 52,
    maxPitch: 84,
  },
  {
    id: 'chords_only',
    label: 'Nur Akkorde',
    sub: 'Ruhige Akkordfolge',
    arrangementMode: 'single',
    voiceFocus: 'VOICE_KEYS_PIANO',
    playMode: 'chords',
    typeToken: 'TYPE_MELODY_LOOP',
    tierToken: 'TIER_LIBRARY',
    genreToken: 'GENRE_TRAP',
    moodTokens: [],
    tempoBpm: 130,
    targetBars: 8,
    minPitch: 36,
    maxPitch: 84,
  },
];

const CUSTOM_VOICE_SHORTCUTS: Array<{ label: string; voices: string[] }> = [
  {
    label: 'Trap-Kit',
    voices: ['VOICE_KEYS_PIANO', 'VOICE_SYNTH', 'VOICE_BASS', 'VOICE_DRUMS_PERC'],
  },
  {
    label: 'Cinematic-Kit',
    voices: ['VOICE_STRINGS_LONG', 'VOICE_BRASS_LONG', 'VOICE_KEYS_PIANO', 'VOICE_BASS'],
  },
  {
    label: 'Piano + Strings',
    voices: ['VOICE_KEYS_PIANO', 'VOICE_STRINGS_LONG'],
  },
  {
    label: 'Orchester-Kern',
    voices: ['VOICE_STRINGS_SHORT', 'VOICE_STRINGS_LONG', 'VOICE_BRASS_LONG', 'VOICE_BASS'],
  },
];

const PLAY_MODE_LABELS: Record<string, string> = {
  melodic: 'Akkorde + Melodie',
  chords: 'Akkorde / Pads',
  mono: 'Solo (Mono)',
  poly: 'Frei',
};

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

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return window.btoa(binary);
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
  const [arrangementMode, setArrangementMode] = useState<'single' | 'custom' | 'full'>('full');
  const [voiceFocus, setVoiceFocus] = useState<string>('VOICE_STRINGS_LONG');
  const [customVoices, setCustomVoices] = useState<string[]>([
    'VOICE_STRINGS_LONG',
    'VOICE_STRINGS_SHORT',
    'VOICE_KEYS_PIANO',
  ]);
  const [playMode, setPlayMode] = useState<GeneratorPlayMode>('poly');
  const [includeDrums, setIncludeDrums] = useState<GeneratorDrumsMode>('auto');
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  // 2. Trigger-Prompt Tokens (ohne untrainierte Geister-Tokens als Default!)
  const [typeToken, setTypeToken] = useState<string>('TYPE_KIT_ARRANGEMENT');
  const [tierToken, setTierToken] = useState<string>('TIER_CURATED');
  const [genreToken, setGenreToken] = useState<string>('GENRE_CINEMATIC');
  const [moodTokens, setMoodTokens] = useState<string[]>([]);
  const [keyToken, setKeyToken] = useState<string>('KEY_D_MIN');
  const [tempoBpm, setTempoBpm] = useState<number>(100);
  const [timeSigToken, setTimeSigToken] = useState<string>('TIMESIG_4_4');
  const [sectionToken, setSectionToken] = useState<string>('');

  // 3. Musikalische Leitplanken
  const [scaleLock, setScaleLock] = useState<boolean>(false);
  const [minPitch, setMinPitch] = useState<number>(36); // C2
  const [maxPitch, setMaxPitch] = useState<number>(84); // C6

  // 4. Optionaler Start-Seed aus hochgeladener MIDI-Datei
  const [seedPanelOpen, setSeedPanelOpen] = useState<boolean>(false);
  const [uploadedSeed, setUploadedSeed] = useState<UploadedSeedMidiInfo | null>(null);
  const [uploadingSeed, setUploadingSeed] = useState<boolean>(false);
  const [seedUploadError, setSeedUploadError] = useState<string | null>(null);
  const [seedDragOver, setSeedDragOver] = useState<boolean>(false);
  const [seedBars, setSeedBars] = useState<number>(4);
  const [seedMode, setSeedMode] = useState<GeneratorSeedMode>('expand');
  const seedFileInputRef = useRef<HTMLInputElement | null>(null);

  const hasActiveSeed = Boolean(uploadedSeed);
  const isSeedContinueLocked = hasActiveSeed && seedMode === 'continue';

  // 5. Sampling-Parameter
  const [targetBars, setTargetBars] = useState<number>(8);
  const [numCandidates, setNumCandidates] = useState<number>(3);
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

  const activeTrainedTokens = useMemo<Set<string> | null>(() => {
    if (!data?.trained_tokens_by_run || !checkpointPath) return null;
    const match = checkpoints.find((ck) => ck.path === checkpointPath);
    if (!match) return null;
    const list = data.trained_tokens_by_run[match.runName];
    return Array.isArray(list) && list.length > 0 ? new Set(list) : null;
  }, [data, checkpointPath, checkpoints]);

  const activeHeaderTokenCounts = useMemo<Record<string, number> | null>(() => {
    if (!data?.header_token_counts_by_run || !checkpointPath) return null;
    const match = checkpoints.find((ck) => ck.path === checkpointPath);
    if (!match) return null;
    return data.header_token_counts_by_run[match.runName] ?? null;
  }, [data, checkpointPath, checkpoints]);

  const isTokenTrained = useCallback(
    (tok: string): boolean => {
      if (!activeTrainedTokens || !tok) return true;
      return activeTrainedTokens.has(tok);
    },
    [activeTrainedTokens]
  );

  // Beim Checkpoint-Wechsel automatisch untrainierte Moods entfernen
  useEffect(() => {
    if (!activeTrainedTokens) return;
    setMoodTokens((prev) => {
      const next = prev.filter((m) => activeTrainedTokens.has(m));
      return next.length === prev.length ? prev : next;
    });
  }, [activeTrainedTokens]);

  const applyQuickPreset = (preset: QuickPreset) => {
    setActivePresetId(preset.id);
    setArrangementMode(preset.arrangementMode);
    if (preset.voiceFocus) setVoiceFocus(preset.voiceFocus);
    if (preset.customVoices) setCustomVoices(preset.customVoices);
    setPlayMode(preset.playMode);
    if (preset.includeDrums) setIncludeDrums(preset.includeDrums);
    setTypeToken(preset.typeToken);
    setTierToken(preset.tierToken);
    setGenreToken(preset.genreToken);
    setMoodTokens(
      activeTrainedTokens
        ? preset.moodTokens.filter((m) => activeTrainedTokens.has(m))
        : preset.moodTokens
    );
    setTempoBpm(preset.tempoBpm);
    setTargetBars(preset.targetBars);
    if (preset.minPitch !== undefined) setMinPitch(preset.minPitch);
    if (preset.maxPitch !== undefined) setMaxPitch(preset.maxPitch);
  };

  const handleArrangementModeChange = (mode: 'single' | 'custom' | 'full') => {
    setActivePresetId(null);
    setArrangementMode(mode);
    if (mode !== 'single' && playMode === 'mono') {
      setPlayMode('poly');
    }
    const isOrch = genreToken === 'GENRE_ORCHESTRAL' || genreToken === 'GENRE_CLASSICAL';
    if (mode === 'full' || mode === 'custom') {
      if (
        typeToken === 'TYPE_MELODY_LOOP' ||
        typeToken === 'TYPE_RHYTHM_LOOP' ||
        typeToken === 'TYPE_INSTRUMENT_PHRASE' ||
        !typeToken
      ) {
        setTypeToken(isOrch ? 'TYPE_SYMPHONY' : 'TYPE_KIT_ARRANGEMENT');
        setTierToken(isOrch ? 'TIER_LIBRARY' : 'TIER_CURATED');
      }
      if (hasActiveSeed) {
        setSeedMode('expand');
      }
    } else if (mode === 'single') {
      if (typeToken === 'TYPE_KIT_ARRANGEMENT' || typeToken === 'TYPE_SYMPHONY') {
        setTypeToken(voiceFocus === 'VOICE_DRUMS_PERC' ? 'TYPE_RHYTHM_LOOP' : 'TYPE_MELODY_LOOP');
        setTierToken('TIER_LIBRARY');
      }
    }
  };

  const handleTypeTokenChange = (nextType: string) => {
    setActivePresetId(null);
    setTypeToken(nextType);
    if (nextType === 'TYPE_KIT_ARRANGEMENT' || nextType === 'TYPE_SYMPHONY') {
      if (arrangementMode === 'single') {
        setArrangementMode('full');
        if (playMode === 'mono') setPlayMode('poly');
      }
      if (nextType === 'TYPE_KIT_ARRANGEMENT') {
        setTierToken('TIER_CURATED');
      } else {
        setTierToken('TIER_LIBRARY');
      }
    } else if (
      nextType === 'TYPE_MELODY_LOOP' ||
      nextType === 'TYPE_RHYTHM_LOOP' ||
      nextType === 'TYPE_INSTRUMENT_PHRASE'
    ) {
      if (arrangementMode === 'full') {
        setArrangementMode('single');
      }
      if (nextType === 'TYPE_RHYTHM_LOOP') {
        setVoiceFocus('VOICE_DRUMS_PERC');
      }
      setTierToken('TIER_LIBRARY');
    }
  };

  const toggleMood = (tok: string) => {
    if (!isTokenTrained(tok)) return;
    setActivePresetId(null);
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
    if (uploadedSeed) {
      if (seedMode === 'expand') {
        const expType =
          typeToken === 'TYPE_SYMPHONY' || typeToken === 'TYPE_KIT_ARRANGEMENT'
            ? typeToken
            : genreToken === 'GENRE_ORCHESTRAL' || genreToken === 'GENRE_CLASSICAL'
            ? 'TYPE_SYMPHONY'
            : 'TYPE_KIT_ARRANGEMENT';
        const toks: string[] = [
          `[SEED-AUSBAU: ${uploadedSeed.filename} · ${seedBars} T.]`,
          expType,
          genreToken,
          uploadedSeed.key_token || keyToken,
        ];
        if (arrangementMode === 'single') {
          toks.push(`+ ${voiceFocus.replace('VOICE_', 'HAS_')}`);
        } else if (arrangementMode === 'custom') {
          for (const v of customVoices) toks.push(`+ ${v.replace('VOICE_', 'HAS_')}`);
        } else {
          toks.push(
            includeDrums === 'yes'
              ? '[+ AUTO-KIT inkl. DRUMS]'
              : includeDrums === 'no'
              ? '[+ AUTO-KIT ohne DRUMS]'
              : '[+ AUTO-KIT]'
          );
        }
        return toks;
      }
      return [
        `[SEED FORTSETZEN: ${uploadedSeed.filename} · erste ${seedBars} Takte · ${uploadedSeed.key_label}${
          uploadedSeed.tempo_bpm ? ` · ${uploadedSeed.tempo_bpm} BPM` : ''
        }]`,
      ];
    }
    const toks: string[] = ['BOS'];
    if (typeToken) toks.push(typeToken);
    if (tierToken) toks.push(tierToken);
    toks.push(genreToken, ...moodTokens, keyToken, nearestTempoToken(tempoBpm), timeSigToken);
    if (arrangementMode === 'single') {
      toks.push(voiceFocus.replace('VOICE_', 'HAS_'));
    } else if (arrangementMode === 'custom') {
      for (const v of customVoices) toks.push(v.replace('VOICE_', 'HAS_'));
    } else {
      toks.push(
        includeDrums === 'yes'
          ? '[AUTO-KIT + DRUMS]'
          : includeDrums === 'no'
          ? '[AUTO-KIT ohne DRUMS]'
          : '[AUTO-KIT: 3–6 Stimmen]'
      );
    }
    if (sectionToken) toks.push(sectionToken);
    toks.push('BAR');
    if (arrangementMode === 'single') {
      toks.push('POS_0', voiceFocus);
    }
    return toks;
  }, [
    uploadedSeed,
    seedMode,
    seedBars,
    typeToken,
    tierToken,
    genreToken,
    moodTokens,
    keyToken,
    tempoBpm,
    timeSigToken,
    sectionToken,
    arrangementMode,
    voiceFocus,
    customVoices,
    includeDrums,
  ]);

  const uploadSeedBuffer = useCallback(async (filename: string, buffer: ArrayBuffer) => {
    setUploadingSeed(true);
    setSeedUploadError(null);
    try {
      const b64 = arrayBufferToBase64(buffer);
      const info = await uploadSeedMidi(filename, b64);
      setUploadedSeed(info);
      setSeedPanelOpen(true);
      setSeedMode(arrangementMode === 'single' ? 'continue' : 'expand');
      const maxAllowed = Math.min(16, Math.max(1, info.total_bars));
      setSeedBars(Math.min(4, maxAllowed));
    } catch (err) {
      setSeedUploadError(
        err instanceof Error ? err.message : 'Seed-MIDI konnte nicht hochgeladen werden.'
      );
    } finally {
      setUploadingSeed(false);
    }
  }, [arrangementMode]);

  const handleSeedFileSelected = async (file: File | null | undefined) => {
    if (!file) return;
    if (!/\.(mid|midi)$/i.test(file.name)) {
      setSeedUploadError('Bitte eine gültige MIDI-Datei (.mid oder .midi) auswählen.');
      return;
    }
    const buf = await file.arrayBuffer();
    await uploadSeedBuffer(file.name, buf);
  };

  const handleUsePreviewAsSeed = async () => {
    if (!previewEntry?.originalBuffer) return;
    await uploadSeedBuffer(previewEntry.name, previewEntry.originalBuffer);
  };

  const handleClearSeed = () => {
    setUploadedSeed(null);
    setSeedUploadError(null);
    if (seedFileInputRef.current) {
      seedFileInputRef.current.value = '';
    }
  };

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
        type_token: typeToken || null,
        tier_token: tierToken || null,
        genre_token: genreToken,
        mood_tokens: moodTokens,
        key_token: keyToken,
        tempo_bpm: tempoBpm,
        time_signature_token: timeSigToken,
        section_token: sectionToken || null,
        allowed_voices: effectiveAllowedVoices,
        play_mode:
          arrangementMode === 'single' && voiceFocus === 'VOICE_DRUMS_PERC'
            ? 'poly'
            : arrangementMode !== 'single' && playMode === 'mono'
            ? 'melodic'
            : playMode,
        include_drums: includeDrums,
        seed_mode: uploadedSeed ? seedMode : 'continue',
        num_candidates: numCandidates,
        min_pitch: minPitch,
        max_pitch: maxPitch,
        scale_lock: scaleLock,
        target_bars: targetBars,
        temperature,
        top_p: topP,
        top_k: topK,
        repetition_penalty: repetitionPenalty,
        seed: parsedSeed !== null && Number.isFinite(parsedSeed) ? Math.round(parsedSeed) : null,
        seed_midi_path: uploadedSeed ? uploadedSeed.path : null,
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

          {/* Schnell-Vorlagen (1-Klick-Ideen) */}
          {!hasActiveSeed && (
            <div className="p-2.5 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#d4dce7] flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-[#5eb1e6]" />
                  Schnell-Vorlagen (1 Klick)
                </span>
                <span className="text-[10px] text-[#7a8799]">Danach frei anpassbar</span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {QUICK_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyQuickPreset(preset)}
                    className={`px-2 py-1.5 rounded border text-left transition-colors ${
                      activePresetId === preset.id
                        ? 'bg-[#1f3448] border-[#5eb1e6]/80 text-white'
                        : 'bg-[#10141a] border-[#28303c] text-[#cfd7e3] hover:border-[#4b6078] hover:text-white'
                    }`}
                  >
                    <div className="font-semibold text-[10.5px] leading-tight">{preset.label}</div>
                    <div className="text-[9.5px] text-[#7e8a9a] truncate mt-0.5">{preset.sub}</div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* 2. Besetzung & Spielstil */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <span className="font-medium text-[#d4dce7] block">2. Besetzung &amp; Spielstil</span>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  { id: 'single', label: '1 Instrument', sub: 'Solo / Loop' },
                  { id: 'custom', label: 'Kombi', sub: 'Eigene Stimmen' },
                  { id: 'full', label: 'Auto-Kit / Alle', sub: 'Modell wählt' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleArrangementModeChange(opt.id)}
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
              <select
                value={voiceFocus}
                onChange={(e) => {
                  setActivePresetId(null);
                  setVoiceFocus(e.target.value);
                }}
                className="w-full px-2.5 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] focus:outline-none focus:border-[#4ea1d3]"
              >
                {(data?.options.voices ?? []).map((v) => (
                  <option key={v.token} value={v.token}>
                    {v.label}
                  </option>
                ))}
              </select>
            )}

            {arrangementMode === 'custom' && (
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-[10px] text-[#7c899b] mr-0.5">Kombis:</span>
                  {CUSTOM_VOICE_SHORTCUTS.map((sc) => (
                    <button
                      key={sc.label}
                      type="button"
                      onClick={() => {
                        setActivePresetId(null);
                        setCustomVoices(sc.voices);
                      }}
                      className="px-1.5 py-0.5 rounded text-[10px] bg-[#19222d] hover:bg-[#233142] border border-[#304055] text-[#a9c8e6]"
                    >
                      {sc.label}
                    </button>
                  ))}
                </div>
                <div className="text-[10.5px] text-[#8390a2]">
                  Aktive Stimmen ({customVoices.length}):
                </div>
                <div className="flex flex-wrap gap-1">
                  {(data?.options.voices ?? []).map((v) => {
                    const active = customVoices.includes(v.token);
                    return (
                      <button
                        key={v.token}
                        type="button"
                        onClick={() => {
                          setActivePresetId(null);
                          toggleCustomVoice(v.token);
                        }}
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

            {arrangementMode === 'full' && (
              <div className="p-2.5 rounded bg-[#10161e] border border-[#243243] space-y-2 text-[10.5px] text-[#9cb5cf]">
                <div>
                  Das Modell wählt passend zu Typ &amp; Genre selbst 3–6 Instrumente und sorgt
                  dafür, dass <strong>alle gewählten Spuren aktiv spielen</strong>.
                </div>
                <div className="flex items-center justify-between gap-2 pt-1 border-t border-[#1e2a39]">
                  <span className="text-[10.5px] text-[#8fa5bd]">Drums im Auto-Kit:</span>
                  <div className="inline-flex rounded overflow-hidden border border-[#2c3c4f]">
                    {(
                      [
                        { id: 'auto', label: 'Auto' },
                        { id: 'yes', label: 'Mit Drums' },
                        { id: 'no', label: 'Ohne' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setActivePresetId(null);
                          setIncludeDrums(opt.id);
                        }}
                        className={`px-2 py-0.5 text-[10px] font-medium transition-colors ${
                          includeDrums === opt.id
                            ? 'bg-[#2a4a68] text-white'
                            : 'bg-[#121821] text-[#899bb0] hover:text-white'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Spielstil (Muster): Akkorde + Melodie vs. Nur Akkorde vs. Solo vs. Frei */}
            {!(arrangementMode === 'single' && voiceFocus === 'VOICE_DRUMS_PERC') && (
              <div className="space-y-1.5 pt-1 border-t border-[#222934]">
                <span className="text-[11px] text-[#9aa5b5] block">Spielstil / Muster</span>
                <div className="grid grid-cols-2 gap-1.5">
                  {(
                    [
                      {
                        id: 'melodic',
                        label: 'Akkorde + Melodie',
                        sub: 'Bewegt, kein Block-Sitzen',
                        show: true,
                      },
                      {
                        id: 'chords',
                        label: 'Nur Akkorde / Pads',
                        sub: 'Ruhige Akkordfolge',
                        show: true,
                      },
                      {
                        id: 'mono',
                        label: 'Solo-Melodie (Mono)',
                        sub: '1 Note gleichzeitig',
                        show: arrangementMode === 'single',
                      },
                      {
                        id: 'poly',
                        label: 'Frei (Modell)',
                        sub: 'Modell entscheidet frei',
                        show: true,
                      },
                    ] as const
                  )
                    .filter((opt) => opt.show)
                    .map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => {
                          setActivePresetId(null);
                          setPlayMode(opt.id);
                        }}
                        className={`px-2 py-1.5 rounded border text-left transition-colors ${
                          playMode === opt.id
                            ? 'bg-[#21364b] border-[#5eb1e6]/80 text-white'
                            : 'bg-[#11151b] border-[#29313d] text-[#8f9baa] hover:text-white'
                        }`}
                      >
                        <div className="font-semibold text-[10.5px]">{opt.label}</div>
                        <div className="text-[9.5px] text-[#7d8a9c] truncate">{opt.sub}</div>
                      </button>
                    ))}
                </div>
              </div>
            )}
          </div>

          {/* Prominentes Banner, sobald ein Start-Seed aktiv ist (auch wenn Punkt 5 zugeklappt ist!) */}
          {uploadedSeed && (
            <div className="px-2.5 py-2 rounded-lg bg-emerald-950/40 border border-emerald-700/60 flex items-center justify-between gap-2 text-[11px]">
              <div className="min-w-0">
                <div className="font-semibold text-emerald-200 truncate">
                  Start-Seed aktiv ({seedMode === 'expand' ? 'Mehrspur-Ausbau' : 'Fortsetzen'}):{' '}
                  <span className="font-mono">{uploadedSeed.filename}</span>
                </div>
                <div className="text-[10px] text-emerald-300/80">
                  {seedMode === 'expand'
                    ? 'Tonart, Tempo & Taktart kommen vom Seed — Besetzung, Typ & Genre steuerst du frei.'
                    : 'Alle Prompt-Werte kommen direkt vom Seed (zum freien Komponieren einfach entfernen).'}
                </div>
              </div>
              <button
                type="button"
                onClick={handleClearSeed}
                className="px-2 py-1 rounded text-[10px] font-medium bg-[#18222a] hover:bg-rose-950/60 border border-emerald-700/50 text-emerald-100 hover:text-rose-200 shrink-0"
              >
                Entfernen
              </button>
            </div>
          )}

          {/* 3. Trigger-Prompt (echte Modell-Tokens) */}
          <div className="p-3 rounded-lg bg-[#14181f] border border-[#272f3b] space-y-2.5">
            <span className="font-medium text-[#d4dce7] block">
              3. Trigger-Prompt (Start-Tokens für das Modell)
            </span>

            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Format / Typ (v2)</span>
                <select
                  disabled={isSeedContinueLocked}
                  value={typeToken}
                  onChange={(e) => handleTypeTokenChange(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  <option value="">Automatisch / Ohne Typ</option>
                  {(data?.options.types ?? []).map((t) => (
                    <option key={t.token} value={t.token}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Qualitäts-Fokus (v2)</span>
                <select
                  disabled={isSeedContinueLocked}
                  value={tierToken}
                  onChange={(e) => setTierToken(e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-[#101318] border border-[#2f3744] text-[#e5ecf5] disabled:opacity-45"
                >
                  <option value="">Ohne Fokus-Tag</option>
                  {(data?.options.tiers ?? []).map((t) => (
                    <option key={t.token} value={t.token}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1 block">
                <span className="text-[11px] text-[#9aa5b5]">Genre</span>
                <select
                  disabled={isSeedContinueLocked}
                  value={genreToken}
                  onChange={(e) => {
                    setActivePresetId(null);
                    setGenreToken(e.target.value);
                  }}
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
                <span className="text-[11px] text-[#9aa5b5]">
                  Tonart {hasActiveSeed ? '(vom Seed)' : ''}
                </span>
                <select
                  disabled={hasActiveSeed}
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
                  disabled={hasActiveSeed}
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
                <span className="text-[11px] text-[#9aa5b5]">
                  Taktart {hasActiveSeed ? '(vom Seed)' : ''}
                </span>
                <select
                  disabled={hasActiveSeed}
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
                <span className="text-[#9aa5b5]">
                  Tempo {hasActiveSeed ? '(vom Seed)' : ''}
                </span>
                <span className="font-mono text-[#7cc4f0] font-semibold">{tempoBpm} BPM</span>
              </div>
              <input
                type="range"
                min={60}
                max={160}
                step={5}
                disabled={hasActiveSeed}
                value={tempoBpm}
                onChange={(e) => setTempoBpm(Number(e.target.value))}
                className="w-full accent-[#5eb1e6] cursor-pointer disabled:opacity-45"
              />
            </label>

            {/* Moods (mit echten Trainings-Zahlen & Warnung bei schwach trainierten Moods) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-[#9aa5b5]">Stimmung / Moods (optional, max. 3)</span>
                <span className="text-[#768294]">{moodTokens.length}/3</span>
              </div>
              <div className="flex flex-wrap gap-1">
                {(data?.options.moods ?? []).map((m) => {
                  const trained = isTokenTrained(m.token);
                  const count = activeHeaderTokenCounts ? activeHeaderTokenCounts[m.token] ?? 0 : null;
                  const isWeak = trained && count !== null && count > 0 && count < 100;
                  const active = moodTokens.includes(m.token);
                  return (
                    <button
                      key={m.token}
                      type="button"
                      disabled={isSeedContinueLocked || !trained}
                      title={
                        !trained
                          ? `„${m.label}“ wurde in diesem Modell nicht trainiert`
                          : isWeak
                          ? `Schwach trainiert (nur ${count} Trainings-Songs) – kann Ergebnisse verschlechtern!`
                          : count !== null
                          ? `${m.label} (${count.toLocaleString('de-DE')} Trainings-Songs)`
                          : m.label
                      }
                      onClick={() => toggleMood(m.token)}
                      className={`px-2 py-0.5 rounded text-[10.5px] border transition-colors ${
                        !trained
                          ? 'bg-[#0e1116] border-[#1f2530] text-[#4c5563] line-through cursor-not-allowed opacity-55'
                          : active
                          ? isWeak
                            ? 'bg-amber-950/75 border-amber-500/80 text-amber-100 disabled:opacity-45'
                            : 'bg-[#21364b] border-[#5eb1e6]/80 text-white disabled:opacity-45'
                          : isWeak
                          ? 'bg-[#17140f] border-amber-800/50 text-amber-300/80 hover:border-amber-500/70 disabled:opacity-45'
                          : 'bg-[#10141a] border-[#28303c] text-[#8d99a8] hover:text-white disabled:opacity-45'
                      }`}
                    >
                      {m.label}
                      {isWeak && count !== null ? ` (${count})` : ''}
                    </button>
                  );
                })}
              </div>
              <p className="text-[10px] text-[#7c8a9c] pt-0.5">
                Tipp: <strong>Ohne Mood</strong> nutzt das Modell 100 % seiner Daten (meist bestes
                Ergebnis). Gelbe Moods haben unter 100 Trainings-Songs.
              </p>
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

          {/* 5. Optional: Eigene MIDI-Datei als Start-Seed laden */}
          <div className="rounded-lg bg-[#14181f] border border-[#272f3b] overflow-hidden">
            <button
              type="button"
              onClick={() => setSeedPanelOpen((v) => !v)}
              className="w-full px-3 py-2 flex items-center justify-between gap-2 text-left hover:bg-[#1a2029] transition-colors"
            >
              <span className="font-medium text-[#cfd7e3] flex items-center gap-1.5 min-w-0">
                <Upload className="w-3.5 h-3.5 text-[#5eb1e6] shrink-0" />
                <span className="truncate">5. Optional: Eigene MIDI als Start-Seed</span>
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                {uploadedSeed && (
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-medium bg-emerald-950/70 border border-emerald-700/60 text-emerald-300">
                    Aktiv
                  </span>
                )}
                {seedPanelOpen ? (
                  <ChevronDown className="w-3.5 h-3.5 text-[#7f8a99]" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5 text-[#7f8a99]" />
                )}
              </div>
            </button>
            {seedPanelOpen && (
              <div className="px-3 pb-3 pt-2 border-t border-[#232a35] space-y-2.5">
                <p className="text-[10.5px] text-[#7e8a9a]">
                  Lade eine beliebige <code>.mid</code>-Datei von deinem PC – das Modell liest die
                  ersten Takte und komponiert ab dort weiter.
                </p>

                <input
                  ref={seedFileInputRef}
                  type="file"
                  accept=".mid,.midi"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    void handleSeedFileSelected(f);
                  }}
                />

                {!uploadedSeed ? (
                  <div className="space-y-2">
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setSeedDragOver(true);
                      }}
                      onDragLeave={() => setSeedDragOver(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setSeedDragOver(false);
                        const f = e.dataTransfer.files?.[0];
                        void handleSeedFileSelected(f);
                      }}
                      onClick={() => !uploadingSeed && seedFileInputRef.current?.click()}
                      className={`p-3 rounded-lg border border-dashed text-center cursor-pointer transition-colors ${
                        seedDragOver
                          ? 'bg-[#1c2f42] border-[#5eb1e6] text-white'
                          : 'bg-[#101318] border-[#313a48] hover:border-[#5eb1e6]/70 text-[#b8c6d8]'
                      }`}
                    >
                      <div className="inline-flex items-center justify-center gap-1.5 text-[11.5px] font-medium">
                        {uploadingSeed ? (
                          <>
                            <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#5eb1e6]" />
                            <span>Analysiere MIDI-Datei…</span>
                          </>
                        ) : (
                          <>
                            <Upload className="w-3.5 h-3.5 text-[#5eb1e6]" />
                            <span>MIDI-Datei vom PC auswählen</span>
                          </>
                        )}
                      </div>
                      <div className="text-[10px] text-[#788496] mt-0.5">
                        oder per Drag &amp; Drop hier ablegen (.mid / .midi)
                      </div>
                    </div>

                    {previewEntry?.originalBuffer && (
                      <button
                        type="button"
                        disabled={uploadingSeed}
                        onClick={() => void handleUsePreviewAsSeed()}
                        className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded text-[11px] font-medium bg-[#182330] hover:bg-[#203042] border border-[#344a61] text-[#b9dcf5] transition-colors disabled:opacity-50"
                      >
                        <Music className="w-3 h-3 text-[#5eb1e6]" />
                        Aktuelle Piano-Roll als Seed übernehmen
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="p-2.5 rounded-lg bg-[#101720] border border-emerald-700/50 space-y-2.5">
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="font-mono text-[11px] font-semibold text-emerald-300 truncate">
                          {uploadedSeed.filename}
                        </div>
                        <div className="text-[10.5px] text-[#95a6ba] mt-0.5">
                          {uploadedSeed.key_label}
                          {uploadedSeed.tempo_bpm ? ` · ${uploadedSeed.tempo_bpm} BPM` : ''} ·{' '}
                          {uploadedSeed.total_bars} Takte · {uploadedSeed.total_notes} Noten
                        </div>
                        {uploadedSeed.voices.length > 0 && (
                          <div className="text-[10px] text-[#7c8ea3] truncate mt-0.5">
                            Spuren: {uploadedSeed.voices.join(', ')}
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={handleClearSeed}
                        className="p-1 rounded text-[#8a97a8] hover:text-rose-300 hover:bg-[#1e2733] transition-colors shrink-0"
                        title="Start-Seed entfernen (zurück zum Prompt)"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>

                    {/* Seed-Verhalten: Nur fortsetzen vs. Mehrspur-Kit drumherum bauen */}
                    <div className="space-y-1">
                      <span className="text-[10.5px] text-[#9aa5b5] block">Wie soll der Seed genutzt werden?</span>
                      <div className="grid grid-cols-2 gap-1.5">
                        <button
                          type="button"
                          onClick={() => setSeedMode('expand')}
                          className={`px-2 py-1.5 rounded border text-left transition-colors ${
                            seedMode === 'expand'
                              ? 'bg-emerald-950/65 border-emerald-500/75 text-white'
                              : 'bg-[#11151b] border-[#29313d] text-[#8f9baa] hover:text-white'
                          }`}
                        >
                          <div className="font-semibold text-[10.5px]">Mehrspur-Ausbau</div>
                          <div className="text-[9.5px] text-[#8aa0b5] truncate">
                            Seed + Kit / weitere Spuren
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => setSeedMode('continue')}
                          className={`px-2 py-1.5 rounded border text-left transition-colors ${
                            seedMode === 'continue'
                              ? 'bg-[#21364b] border-[#5eb1e6]/80 text-white'
                              : 'bg-[#11151b] border-[#29313d] text-[#8f9baa] hover:text-white'
                          }`}
                        >
                          <div className="font-semibold text-[10.5px]">Nur fortsetzen</div>
                          <div className="text-[9.5px] text-[#8aa0b5] truncate">
                            Gleiche Spur weiterspinnen
                          </div>
                        </button>
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="text-[#9aa5b5]">Übernommene Start-Takte</span>
                        <span className="font-mono text-[#7cc4f0] font-semibold">
                          {seedBars} / {Math.min(16, Math.max(1, uploadedSeed.total_bars))} Takte
                        </span>
                      </div>
                      <input
                        type="range"
                        min={1}
                        max={Math.min(16, Math.max(1, uploadedSeed.total_bars))}
                        step={1}
                        value={seedBars}
                        onChange={(e) => setSeedBars(Number(e.target.value))}
                        className="w-full accent-[#5eb1e6] cursor-pointer"
                      />
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={uploadingSeed}
                        onClick={() => seedFileInputRef.current?.click()}
                        className="flex-1 inline-flex items-center justify-center gap-1 px-2 py-1 rounded text-[10.5px] bg-[#18212c] hover:bg-[#212e3d] border border-[#2d3b4d] text-[#c7d6e8] transition-colors"
                      >
                        <Upload className="w-3 h-3" />
                        Andere Datei wählen
                      </button>
                      <button
                        type="button"
                        onClick={handleClearSeed}
                        className="px-2 py-1 rounded text-[10.5px] bg-[#1b1f26] hover:bg-rose-950/50 border border-[#303845] text-[#aab5c4] hover:text-rose-200 transition-colors"
                      >
                        Entfernen
                      </button>
                    </div>
                  </div>
                )}

                {seedUploadError && (
                  <div className="p-2 rounded bg-rose-950/40 border border-rose-700/50 text-[11px] text-rose-200 flex items-start gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                    <span>{seedUploadError}</span>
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

            {/* Qualitäts-Auswahl (Best-of-3) */}
            <div className="space-y-1.5 pt-1 border-t border-[#222934]">
              <span className="text-[11px] font-medium text-[#d4dce7] block">
                Qualitäts-Auswahl
              </span>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => setNumCandidates(3)}
                  className={`px-2 py-1.5 rounded border text-left transition-colors ${
                    numCandidates === 3
                      ? 'bg-[#1f364d] border-[#5eb1e6]/80 text-white'
                      : 'bg-[#10141a] border-[#28303c] text-[#8d99a8] hover:text-white'
                  }`}
                >
                  <div className="font-semibold text-[10.5px]">Beste aus 3 (Empfohlen)</div>
                  <div className="text-[9.5px] text-[#7e8a9a] truncate">
                    Prüft Spuren, Tonart &amp; Abwechslung
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => setNumCandidates(1)}
                  className={`px-2 py-1.5 rounded border text-left transition-colors ${
                    numCandidates === 1
                      ? 'bg-[#1f364d] border-[#5eb1e6]/80 text-white'
                      : 'bg-[#10141a] border-[#28303c] text-[#8d99a8] hover:text-white'
                  }`}
                >
                  <div className="font-semibold text-[10.5px]">Schnell (1 Wurf)</div>
                  <div className="text-[9.5px] text-[#7e8a9a] truncate">
                    Einzelner direkter Durchlauf
                  </div>
                </button>
              </div>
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
                {numCandidates > 1
                  ? `Prüfe ${numCandidates} Ideen auf RTX 5090…`
                  : 'Komponiere auf RTX 5090…'}
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                {numCandidates > 1
                  ? `Neue MIDI generieren (Beste aus ${numCandidates})`
                  : 'Neue MIDI generieren'}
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
                        {item.quality && (
                          <>
                            <span>·</span>
                            <span
                              className="font-mono text-emerald-300"
                              title={
                                item.quality.candidate_scores
                                  ? `Kandidaten-Scores: ${item.quality.candidate_scores.join(' / ')}`
                                  : undefined
                              }
                            >
                              {Math.round(item.quality.score)}/100
                            </span>
                          </>
                        )}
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
              {activeGenMeta.prompt.play_mode &&
                activeGenMeta.prompt.play_mode !== 'poly' && (
                  <span className="px-1.5 py-0.5 rounded bg-violet-950/70 border border-violet-700/50 font-mono text-[10px] text-violet-200">
                    {PLAY_MODE_LABELS[activeGenMeta.prompt.play_mode] ??
                      activeGenMeta.prompt.play_mode}
                  </span>
                )}
              {activeGenMeta.quality && (
                <span
                  className="px-1.5 py-0.5 rounded bg-emerald-950/75 border border-emerald-600/60 font-mono text-[10.5px] text-emerald-200"
                  title={
                    activeGenMeta.quality.candidate_scores
                      ? `Bewertung: ${activeGenMeta.quality.score}/100 (Kandidaten: ${activeGenMeta.quality.candidate_scores.join(', ')}) · ${activeGenMeta.quality.unique_gen_bars}/${activeGenMeta.quality.bars_achieved} verschiedene Takte · ${activeGenMeta.quality.unique_velocities} Dynamik-Stufen`
                      : undefined
                  }
                >
                  Qualität {Math.round(activeGenMeta.quality.score)}/100
                  {activeGenMeta.quality.candidates_evaluated &&
                  activeGenMeta.quality.candidates_evaluated > 1
                    ? ` (Beste aus ${activeGenMeta.quality.candidates_evaluated})`
                    : ''}
                  {' · '}
                  {activeGenMeta.quality.active_voices}/{activeGenMeta.quality.expected_voices}{' '}
                  Spuren
                  {activeGenMeta.quality.key_fit_pct !== null
                    ? ` · ${activeGenMeta.quality.key_fit_pct}% Tonart`
                    : ''}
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
