import type {
  BatchResponse,
  DrumKitOption,
  JobState,
  LibraryState,
  PlaylistItem,
  RenderSystemsPayload,
  ScoreDocument,
  SongSummary,
  WaveformData,
} from "../types/score";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore non-json body
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export function fetchSongs(): Promise<SongSummary[]> {
  return jsonFetch<SongSummary[]>("/api/songs");
}

export function fetchLibrary(): Promise<LibraryState> {
  return jsonFetch<LibraryState>("/api/library");
}

export function saveSongOrder(songIds: string[]): Promise<LibraryState> {
  return jsonFetch<LibraryState>("/api/library/order", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ song_ids: songIds }),
  });
}

export function createPlaylist(name: string, songIds: string[] = []): Promise<PlaylistItem> {
  return jsonFetch<PlaylistItem>("/api/library/playlists", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, song_ids: songIds }),
  });
}

export function updatePlaylist(
  playlistId: string,
  patch: { name?: string; song_ids?: string[] }
): Promise<PlaylistItem> {
  return jsonFetch<PlaylistItem>(`/api/library/playlists/${encodeURIComponent(playlistId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export function deletePlaylist(playlistId: string): Promise<{ deleted: string }> {
  return jsonFetch<{ deleted: string }>(`/api/library/playlists/${encodeURIComponent(playlistId)}`, {
    method: "DELETE",
  });
}

export function fetchDrumKits(): Promise<DrumKitOption[]> {
  return jsonFetch<DrumKitOption[]>("/api/songs/drum-kits");
}

export function switchSongDrumKit(songId: string, drumKit: string): Promise<ScoreDocument> {
  return jsonFetch<ScoreDocument>(`/api/songs/${encodeURIComponent(songId)}/kit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ drum_kit: drumKit }),
  });
}

export function fetchScore(songId: string): Promise<ScoreDocument> {
  return jsonFetch<ScoreDocument>(`/api/songs/${encodeURIComponent(songId)}`);
}

export function deleteSong(songId: string): Promise<{ deleted: string }> {
  return jsonFetch<{ deleted: string }>(`/api/songs/${encodeURIComponent(songId)}`, {
    method: "DELETE",
  });
}

export function saveScore(songId: string, score: ScoreDocument, reexport = true): Promise<ScoreDocument> {
  return jsonFetch<ScoreDocument>(
    `/api/songs/${encodeURIComponent(songId)}/score?reexport=${reexport ? "true" : "false"}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(score),
    }
  );
}

/** "bars": up to 4 bars per row (as in the PDF); "two": 2 bars; "bar": one bar; "half": 2 beats per row. */
export type ScoreLayout = "bars" | "two" | "bar" | "half";

export function fetchRenderSystems(songId: string, layout: ScoreLayout = "bars"): Promise<RenderSystemsPayload> {
  return jsonFetch<RenderSystemsPayload>(`/api/songs/${encodeURIComponent(songId)}/render-systems?layout=${layout}`);
}

export function fetchWaveform(songId: string): Promise<WaveformData> {
  return jsonFetch<WaveformData>(`/api/songs/${encodeURIComponent(songId)}/waveform`);
}

export function uploadAudioJob(
  file: File,
  title: string,
  bpmHint: "auto" | "1x" | "2x"
): Promise<JobState> {
  const form = new FormData();
  form.append("file", file);
  if (title.trim()) form.append("title", title.trim());
  form.append("bpm_hint", bpmHint);
  return jsonFetch<JobState>("/api/jobs/upload", {
    method: "POST",
    body: form,
  });
}

export interface BatchFileItem {
  file: File;
  title: string;
}

export interface BatchUrlItem {
  url: string;
  title: string;
}

export function submitBatch(
  files: BatchFileItem[],
  urls: BatchUrlItem[],
  bpmHint: "auto" | "1x" | "2x",
  allowDuplicates: boolean
): Promise<BatchResponse> {
  const form = new FormData();
  for (const f of files) form.append("files", f.file);
  form.append("file_titles", JSON.stringify(files.map((f) => f.title.trim())));
  form.append("urls", urls.map((u) => u.url.trim()).join("\n"));
  form.append(
    "url_titles",
    JSON.stringify(Object.fromEntries(urls.filter((u) => u.title.trim()).map((u) => [u.url.trim(), u.title.trim()])))
  );
  form.append("bpm_hint", bpmHint);
  form.append("allow_duplicates", allowDuplicates ? "true" : "false");
  return jsonFetch<BatchResponse>("/api/jobs/batch", { method: "POST", body: form });
}

export function fetchJobs(batchId: string): Promise<JobState[]> {
  return jsonFetch<JobState[]>(`/api/jobs?batch_id=${encodeURIComponent(batchId)}`);
}

export function cancelJob(jobId: string): Promise<JobState> {
  return jsonFetch<JobState>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export function submitUrlJob(
  url: string,
  title: string,
  bpmHint: "auto" | "1x" | "2x"
): Promise<JobState> {
  return jsonFetch<JobState>("/api/jobs/url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: url.trim(),
      title: title.trim() || null,
      bpm_hint: bpmHint,
    }),
  });
}

export function uploadDrumTrack(songId: string, file: File): Promise<JobState> {
  const form = new FormData();
  form.append("file", file);
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/drum-track`, { method: "POST", body: form });
}

export interface StemFile {
  key: string;
  name: string;
  size: number;
}

export function fetchStemFiles(songId: string): Promise<{ instruments_ready: boolean; files: StemFile[] }> {
  return jsonFetch(`/api/songs/${encodeURIComponent(songId)}/stems-files`);
}

export function stemFileUrl(songId: string, key: string): string {
  return `/api/songs/${encodeURIComponent(songId)}/stems-files/${encodeURIComponent(key)}`;
}

export function fetchInstruments(songId: string): Promise<{ available: boolean }> {
  return jsonFetch<{ available: boolean }>(`/api/songs/${encodeURIComponent(songId)}/instruments`);
}

export function separateInstruments(songId: string): Promise<JobState> {
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/instruments`, { method: "POST" });
}

/** Separate guitar/bass/vocals/piano (once) and zip every stem as WAV; download when the job is done. */
export function buildStemsPack(songId: string): Promise<JobState> {
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/stems-pack`, { method: "POST" });
}

export function removeDrumTrack(songId: string): Promise<JobState> {
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/drum-track`, { method: "DELETE" });
}

/** Follow a background job over SSE until it finishes; returns an unsubscribe function. */
export function watchJob(jobId: string, onUpdate: (job: JobState) => void): () => void {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  es.onmessage = (evt) => {
    const job: JobState = JSON.parse(evt.data);
    onUpdate(job);
    if (job.status === "done" || job.status === "error") es.close();
  };
  return () => es.close();
}

export type MediaTrack =
  | "original"
  | "drums"
  | "no_drums"
  | "synth"
  | "compare_mix"
  | "drums_ab"
  | "backing_plus_drums"
  | InstrumentTrack;

export const INSTRUMENT_TRACKS = ["guitar", "bass", "vocals", "piano", "other"] as const;
export type InstrumentTrack = (typeof INSTRUMENT_TRACKS)[number];

export function mediaUrl(songId: string, track: MediaTrack, rev = 0): string {
  const base = `/api/songs/${encodeURIComponent(songId)}/media/${track}`;
  return rev > 0 ? `${base}?v=${rev}` : base;
}

export interface MixEntry {
  track: "original" | "drums" | "no_drums" | "synth" | InstrumentTrack;
  gain: number;
  pan: number;
}

/** Server-rendered stereo mix of the custom mixer state (gain/pan per track). */
export function customMixUrl(songId: string, entries: MixEntry[], rev = 0): string {
  const mix = entries.map((e) => `${e.track}:${e.gain.toFixed(2)}:${e.pan.toFixed(2)}`).join(",");
  const base = `/api/songs/${encodeURIComponent(songId)}/media/custom_mix?mix=${encodeURIComponent(mix)}`;
  return rev > 0 ? `${base}&v=${rev}` : base;
}

export function exportUrl(
  songId: string,
  kind: "pdf" | "midi" | "compare_mp3" | "backing_plus_mp3" | "html" | "stems_pack",
  download = false
): string {
  return `/api/songs/${encodeURIComponent(songId)}/exports/${kind}${download ? "?download=1" : ""}`;
}
