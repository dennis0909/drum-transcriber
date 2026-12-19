export const VOICE_CODES = [
  "CR2",
  "CR",
  "RC",
  "HO",
  "HS",
  "HH",
  "RD",
  "RB",
  "T1",
  "T2",
  "SD",
  "SR",
  "SG",
  "FT",
  "BD",
  "HF",
] as const;

export type VoiceCode = (typeof VOICE_CODES)[number];

export const VOICE_LABELS: Record<VoiceCode, { name: string; group: string; badgeClass: string }> = {
  CR2: { name: "Crash 2", group: "鈸", badgeClass: "bg-slate-700 text-slate-100 border-slate-500" },
  CR: { name: "Crash 1", group: "鈸", badgeClass: "bg-slate-700 text-white border-slate-400" },
  RC: { name: "Crash Roll (鈸滾奏)", group: "鈸", badgeClass: "bg-violet-600/30 text-violet-200 border-violet-500" },
  HO: { name: "Open Hi-Hat", group: "鈸", badgeClass: "bg-blue-600/30 text-blue-200 border-blue-500" },
  HS: { name: "半開 Hi-Hat", group: "鈸", badgeClass: "bg-cyan-600/30 text-cyan-200 border-cyan-500" },
  HH: { name: "Closed Hi-Hat", group: "鈸", badgeClass: "bg-slate-800 text-slate-200 border-slate-600" },
  RD: { name: "Ride 鈸面", group: "鈸", badgeClass: "bg-slate-800 text-slate-200 border-slate-600" },
  RB: { name: "Ride Bell ◆", group: "鈸", badgeClass: "bg-amber-600/30 text-amber-200 border-amber-500" },
  T1: { name: "Tone 1 高桶", group: "桶", badgeClass: "bg-teal-700/40 text-teal-200 border-teal-500" },
  T2: { name: "Tone 2 中桶", group: "桶", badgeClass: "bg-teal-700/40 text-teal-200 border-teal-500" },
  SD: { name: "Snare 小鼓", group: "鼓", badgeClass: "bg-slate-700 text-white border-slate-500" },
  SR: { name: "Snare 重音 >", group: "鼓", badgeClass: "bg-rose-600/30 text-rose-200 border-rose-500" },
  SG: { name: "Snare 鬼音 (●)", group: "鼓", badgeClass: "bg-slate-800 text-slate-400 border-slate-600" },
  FT: { name: "Floor Tone", group: "桶", badgeClass: "bg-teal-700/40 text-teal-200 border-teal-500" },
  BD: { name: "Kick 大鼓", group: "腳", badgeClass: "bg-sky-700/30 text-sky-200 border-sky-500" },
  HF: { name: "Foot Hi-Hat", group: "腳", badgeClass: "bg-slate-800 text-slate-300 border-slate-600" },
};

export interface HitEvent {
  v: VoiceCode;
  vel: number;
  time_sec?: number | null;
  confidence?: number;
}

export interface TupletGroup {
  beat: number;
  division: 3 | 6 | 8;
  hits: HitEvent[][];
}

export type TempoEdit = {
  kind: "step"|"accel"|"rit"|"return"|"hide";
  beat: number;
  bpm: number|null;
};
export type TempoMark = {
  kind: Exclude<TempoEdit["kind"],"hide">|"start";
  beat: number;
  bpm: number;
  source: "auto"|"manual"|"review";
};

export interface BarData {
  tempo_edit?: TempoEdit|null;
  tempo_mark?: TempoMark|null;
  original_beats?: number[]|null;
  bar: number;
  start_sec: number;
  end_sec: number;
  beat_times: number[];
  local_bpm: number;
  is_tacet: boolean;
  feel: "standard" | "half_time" | "tacet";
  dynamics: string;
  confidence: number;
  needs_review: boolean;
  review_reason: string;
  grid_16: HitEvent[][];
  tuplets: TupletGroup[];
  cue: string;
  section_code?: string | null;
}

export interface SectionInfo {
  id: string;
  code: string;
  name: string;
  start_bar: number;
  end_bar: number;
  start_sec: number;
  end_sec: number;
  avg_bpm: number;
  feel: string;
  dynamics: string;
  primary_cymbal: string;
  note: string;
}

export interface BeatPoint {
  bar: number;
  beat: number;
  time_sec: number;
  is_downbeat: boolean;
  local_bpm: number;
}

export interface ScoreMeta {
  title: string;
  source_file: string;
  duration_sec: number;
  time_signature: string;
  beats_per_bar: number;
  primary_bpm: number;
  double_time_bpm: number;
  bpm_range: [number, number];
  total_bars: number;
  active_drum_bars: number;
  anacrusis_beats: number;
  drum_kit?: string;
  models_used: Record<string, string>;
}

export interface DrumKitOption {
  id: string;
  name: string;
  subtitle: string;
}

export interface PlaylistItem {
  id: string;
  name: string;
  song_ids: string[];
  created_at: number;
  updated_at: number;
}

export interface LibraryState {
  song_order: string[];
  playlists: PlaylistItem[];
}

export interface ScoreDocument {
  schema_version: string;
  meta: ScoreMeta;
  beats: BeatPoint[];
  sections: SectionInfo[];
  bars: BarData[];
  exports: Record<string, string>;
}

export interface SongSummary {
  id: string;
  title: string;
  duration_sec: number;
  primary_bpm: number;
  double_time_bpm: number;
  time_signature: string;
  total_bars: number;
  active_drum_bars: number;
  sections_count: number;
  has_pdf: boolean;
  updated_at: number;
}

export interface JobState {
  job_id: string;
  project_id: string;
  title: string;
  source_type: "upload" | "url" | "drum_track" | "stems_pack" | "instruments";
  status: "queued" | "running" | "done" | "error" | "cancelled";
  stage: number;
  total_stages: number;
  progress: number;
  message: string;
  error?: string | null;
  created_at: number;
  updated_at: number;
  batch_id?: string | null;
  /** 1 = next to run; only while queued. */
  queue_position?: number | null;
  /** Picked up by the worker but another analysis holds the heavy-work lock. */
  waiting_for_lock?: boolean;
}

export interface RejectedItem {
  name: string;
  reason: string;
  existing_project_id?: string | null;
}

export interface BatchResponse {
  batch_id: string;
  accepted: JobState[];
  rejected: RejectedItem[];
}

export interface RenderBarBox {
  bar: number;
  bar_end: number;
  x: number;
  w: number;
  start_sec: number;
  end_sec: number;
  is_tacet: boolean;
  needs_review: boolean;
  review_reason?: string;
  confidence?: number;
  section_code?: string | null;
  /** Beat start times plus the bar end, paired with beat_x notehead anchors (viewBox units). */
  beat_times?: number[];
  beat_x?: number[];
}

export interface RenderSystemItem {
  index: number;
  viewbox_w: number;
  viewbox_h: number;
  svg: string;
  bars: RenderBarBox[];
}

export interface RenderSystemsPayload {
  total_bars: number;
  legend_svg: string;
  systems: RenderSystemItem[];
}

export interface WaveformData {
  duration_sec: number;
  peaks: number[];
}

export interface LoopRange {
  startBar: number;
  endBar: number;
  startSec: number;
  endSec: number;
}
