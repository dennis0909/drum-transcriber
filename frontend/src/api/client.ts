import {offline,pinned,activeVersion,entries,offlineLibrary,savedPack,savedUrl} from "../offline/storage";
import {
  getDemoCustomMixUrl,
  getDemoMediaUrl,
  prepareDemoSongAudioById,
} from "../demo/demoAudio";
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
  VoiceCode,
} from "../types/score";

export const DEMO_MODE = import.meta.env.VITE_DEMO_MODE === "true";

const DEMO_LIB_STORAGE_KEY = "drumforge_demo_library_v1";
const DEMO_DRUM_KITS: DrumKitOption[] = [
  { id: "black_pearl", name: "Pearl 錄音室搖滾", subtitle: 'Pearl 22" / Sabian AA·AAX（均衡百搭）' },
  { id: "red_zeppelin", name: "Ludwig 重搖滾", subtitle: 'Ludwig 26" / Pork Pie / Zildjian A·K（厚實猛烈）' },
  { id: "pop_bright", name: "Pearl 清脆流行", subtitle: "亮小鼓 / 收斂延音（Disco / Pop 清晰）" },
];

interface DemoIndexData {
  songs: SongSummary[];
  library: LibraryState;
}

const demoCache: {
  indexPromise: Promise<DemoIndexData> | null;
  songs: SongSummary[] | null;
  library: LibraryState | null;
  scores: Map<string, ScoreDocument>;
  revs: Map<string, number>;
  waveforms: Map<string, WaveformData>;
  systems: Map<string, RenderSystemsPayload>;
} = {
  indexPromise: null,
  songs: null,
  library: null,
  scores: new Map(),
  revs: new Map(),
  waveforms: new Map(),
  systems: new Map(),
};

function demoAssetUrl(relPath: string): string {
  const base = import.meta.env.BASE_URL || "/";
  const prefix = base.endsWith("/") ? base : `${base}/`;
  return `${prefix}demo/${relPath}`;
}

function saveDemoLibrary(lib: LibraryState): void {
  try {
    window.localStorage.setItem(DEMO_LIB_STORAGE_KEY, JSON.stringify(lib));
  } catch {
    // ignore storage failures
  }
}

function loadDemoLibraryOverlay(base: LibraryState): LibraryState {
  try {
    const raw = window.localStorage.getItem(DEMO_LIB_STORAGE_KEY);
    if (!raw) return base;
    const parsed = JSON.parse(raw) as Partial<LibraryState>;
    if (Array.isArray(parsed.song_order) && Array.isArray(parsed.playlists)) {
      return { song_order: parsed.song_order, playlists: parsed.playlists };
    }
  } catch {
    // ignore corrupted local storage
  }
  return base;
}

function orderedDemoSongs(songs: SongSummary[], order: string[]): SongSummary[] {
  const byId = new Map(songs.map((s) => [s.id, s]));
  const seen = new Set<string>();
  const out: SongSummary[] = [];
  for (const id of order) {
    const item = byId.get(id);
    if (item && !seen.has(id)) {
      out.push(item);
      seen.add(id);
    }
  }
  for (const item of songs) {
    if (!seen.has(item.id)) out.push(item);
  }
  return out;
}

async function ensureDemoIndex(): Promise<{ songs: SongSummary[]; library: LibraryState }> {
  if (demoCache.songs && demoCache.library) {
    return { songs: demoCache.songs, library: demoCache.library };
  }
  if (!demoCache.indexPromise) {
    demoCache.indexPromise = jsonFetch<DemoIndexData>(demoAssetUrl("index.json"));
  }
  const data = await demoCache.indexPromise;
  const lib = loadDemoLibraryOverlay(data.library);
  const songs = orderedDemoSongs(data.songs, lib.song_order);
  demoCache.songs = songs;
  demoCache.library = lib;
  return { songs, library: lib };
}

function demoUnsupportedError(): Error {
  return new Error("Demo 展示模式未開放 AI 採譜與後端檔案操作");
}

async function jsonFetch<T>(url: string, init?: RequestInit, inspect?: (headers: Headers) => void): Promise<T> {
  if(offline) throw Error("請回到線上曲庫操作。");
  const res = await fetch(url, init).catch(error=>{
    if(!DEMO_MODE && (!init?.signal?.aborted || init.signal.reason?.name==="TimeoutError") && url.startsWith("/api/")) window.dispatchEvent(new Event("df-unreachable"));
    throw error;
  });
  if(!DEMO_MODE && res.status===503) window.dispatchEvent(new Event("df-unreachable"));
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
  inspect?.(res.headers);
  return res.json() as Promise<T>;
}

export async function fetchSongs(): Promise<SongSummary[]> {
  if(offline) return (await entries()).map(e=>e.song);
  if (DEMO_MODE) {
    const { songs, library } = await ensureDemoIndex();
    return orderedDemoSongs(songs, library.song_order);
  }
  return jsonFetch<SongSummary[]>("/api/songs",{signal:AbortSignal.timeout(6500)});
}

export async function fetchLibrary(): Promise<LibraryState> {
  if(offline) return offlineLibrary();
  if (DEMO_MODE) {
    const { library } = await ensureDemoIndex();
    return { ...library, playlists: [...library.playlists], song_order: [...library.song_order] };
  }
  return jsonFetch<LibraryState>("/api/library");
}

export async function saveSongOrder(songIds: string[]): Promise<LibraryState> {
  if (DEMO_MODE) {
    const { songs, library } = await ensureDemoIndex();
    const nextLib: LibraryState = { ...library, song_order: [...songIds] };
    demoCache.library = nextLib;
    demoCache.songs = orderedDemoSongs(songs, nextLib.song_order);
    saveDemoLibrary(nextLib);
    return nextLib;
  }
  return jsonFetch<LibraryState>("/api/library/order", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ song_ids: songIds }),
  });
}

export async function createPlaylist(name: string, songIds: string[] = []): Promise<PlaylistItem> {
  if (DEMO_MODE) {
    const { library } = await ensureDemoIndex();
    const now = Math.floor(Date.now() / 1000);
    const created: PlaylistItem = {
      id: `pl_demo_${Date.now().toString(36)}`,
      name: name.trim(),
      song_ids: [...songIds],
      created_at: now,
      updated_at: now,
    };
    const nextLib: LibraryState = { ...library, playlists: [...library.playlists, created] };
    demoCache.library = nextLib;
    saveDemoLibrary(nextLib);
    return created;
  }
  return jsonFetch<PlaylistItem>("/api/library/playlists", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, song_ids: songIds }),
  });
}

export async function updatePlaylist(
  playlistId: string,
  patch: { name?: string; song_ids?: string[] }
): Promise<PlaylistItem> {
  if (DEMO_MODE) {
    const { library } = await ensureDemoIndex();
    const now = Math.floor(Date.now() / 1000);
    let updatedItem: PlaylistItem | null = null;
    const playlists = library.playlists.map((pl) => {
      if (pl.id !== playlistId) return pl;
      updatedItem = {
        ...pl,
        ...(patch.name !== undefined ? { name: patch.name.trim() } : {}),
        ...(patch.song_ids !== undefined ? { song_ids: [...patch.song_ids] } : {}),
        updated_at: now,
      };
      return updatedItem;
    });
    if (!updatedItem) throw new Error("找不到播放清單");
    const nextLib: LibraryState = { ...library, playlists };
    demoCache.library = nextLib;
    saveDemoLibrary(nextLib);
    return updatedItem;
  }
  return jsonFetch<PlaylistItem>(`/api/library/playlists/${encodeURIComponent(playlistId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export async function deletePlaylist(playlistId: string): Promise<{ deleted: string }> {
  if (DEMO_MODE) {
    const { library } = await ensureDemoIndex();
    const nextLib: LibraryState = {
      ...library,
      playlists: library.playlists.filter((pl) => pl.id !== playlistId),
    };
    demoCache.library = nextLib;
    saveDemoLibrary(nextLib);
    return { deleted: playlistId };
  }
  return jsonFetch<{ deleted: string }>(`/api/library/playlists/${encodeURIComponent(playlistId)}`, {
    method: "DELETE",
  });
}

export async function fetchDrumKits(): Promise<DrumKitOption[]> {
  if(offline) return [];
  if (DEMO_MODE) return DEMO_DRUM_KITS;
  return jsonFetch<DrumKitOption[]>("/api/songs/drum-kits");
}

// Bind preconditions to the actual snapshot. A late GET must never
// silently upgrade the version used by a different editor.
const versions = new WeakMap<object, string>();
export const scoreVersion = (doc:ScoreDocument)=>versions.get(doc);
const failedExports = new WeakSet<ScoreDocument>();
export const exportFailed = (doc: ScoreDocument) => failedExports.has(doc);
export function checkSystems(doc: ScoreDocument, systems: RenderSystemsPayload, requireRevision=false) {
  if (requireRevision && !DEMO_MODE && (!versions.has(doc) || !versions.has(systems)))
    throw new Error("缺少譜面版本，無法核准演出譜。");
  if (versions.has(systems) && versions.get(systems) !== versions.get(doc))
    throw new Error("鼓譜版本已變更，請重載後再試。");
  return systems;
}
export const editionNames = {tempo:"變速版",nuance:"細節版",enhanced:"前版",legacy:"原始譜"} as const;
export type Edition = keyof typeof editionNames;
const editions = new WeakMap<ScoreDocument,Edition[]>();
const learning = new WeakSet<ScoreDocument>();
export const canLearn = (doc:ScoreDocument) => learning.has(doc);
export function availableEditions(doc:ScoreDocument) {
  return editions.get(doc) ?? [];
}

export interface LearnedChange {
  beat:number;division:number;slot:number;add:VoiceCode[];remove:VoiceCode[];examples:number[];kept?:boolean;
}
export function fetchCorrections(id:string,doc:ScoreDocument,bar:number,signal:AbortSignal) {
  return jsonFetch<LearnedChange[]>(`/api/songs/${encodeURIComponent(id)}/corrections/${bar}?include_kept=true`,{
    headers:precondition(doc),signal,cache:"no-store",
  });
}

export function setCorrectionPreference(id:string,doc:ScoreDocument,bar:number,item:LearnedChange,keep:boolean) {
  const {beat,division,slot,add,remove} = item;
  return jsonFetch<LearnedChange[]>(`/api/songs/${encodeURIComponent(id)}/corrections/${bar}/preference`,{
    method:"PUT",headers:precondition(doc),body:JSON.stringify({beat,division,slot,add,remove,keep}),
  });
}

async function scoreRequest(url: string, init?: RequestInit) {
  let etag = "", failed = false, local = false, labels = "";
  const doc = await jsonFetch<ScoreDocument>(url, init, headers => {
    etag = headers.get("ETag") ?? "";
    labels = headers.get("X-Score-Editions") ?? "";
    local = headers.get("X-Local-Learning") === "1";
    failed = headers.get("X-Export-Status") === "failed";
  });
  if (local && etag && !DEMO_MODE) learning.add(doc);
  editions.set(doc,labels.split(",").filter((v):v is Edition=>Object.prototype.hasOwnProperty.call(editionNames,v)));
  if (etag) versions.set(doc, etag);
  if (failed) failedExports.add(doc);
  return doc;
}
function precondition(base: ScoreDocument) {
  const token = versions.get(base);
  if (!token) throw new Error("缺少譜面版本，請確認後端已更新並重新載入。");
  return { "Content-Type": "application/json", "If-Match": token };
}
export function activateEdition(id: string, edition: Edition, base: ScoreDocument) {
  return scoreRequest(`/api/songs/${encodeURIComponent(id)}/editions/${edition}`, {
    method: "POST", headers: precondition(base),
  });
}

export function retryExport(id: string, base: ScoreDocument) {
  return scoreRequest(`/api/songs/${encodeURIComponent(id)}/reexport`, {
    method: "POST", headers: precondition(base),
  });
}

export async function switchSongDrumKit(songId: string, drumKit: string, base: ScoreDocument): Promise<ScoreDocument> {
  if (DEMO_MODE) {
    const cur = demoCache.scores.get(songId) ?? (await fetchScore(songId));
    const nextScore: ScoreDocument = {
      ...cur,
      meta: { ...cur.meta, drum_kit: drumKit },
    };
    const nextRev = (demoCache.revs.get(songId) ?? 0) + 1;
    demoCache.scores.set(songId, nextScore);
    demoCache.revs.set(songId, nextRev);
    prepareDemoSongAudioById(songId, nextScore, nextRev);
    return nextScore;
  }
  return scoreRequest(`/api/songs/${encodeURIComponent(songId)}/kit`, {
    method: "POST",
    headers: precondition(base),
    body: JSON.stringify({ drum_kit: drumKit }),
  });
}

export async function fetchScore(songId: string): Promise<ScoreDocument> {
  if(offline){
    const score=savedPack(songId).score;
    versions.set(score,activeVersion(songId)!);
    return score;
  }
  if (DEMO_MODE) {
    let sc = demoCache.scores.get(songId);
    if (!sc) {
      sc = await jsonFetch<ScoreDocument>(demoAssetUrl(`${encodeURIComponent(songId)}/score.json`));
      demoCache.scores.set(songId, sc);
    }
    const rev = demoCache.revs.get(songId) ?? 0;
    prepareDemoSongAudioById(songId, sc, rev);
    return sc;
  }
  return scoreRequest(`/api/songs/${encodeURIComponent(songId)}`);
}

export function deleteSong(songId: string): Promise<{ deleted: string }> {
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
  return jsonFetch<{ deleted: string }>(`/api/songs/${encodeURIComponent(songId)}`, {
    method: "DELETE",
  });
}

export async function saveScore(songId: string, score: ScoreDocument, base: ScoreDocument, reexport = true): Promise<ScoreDocument> {
  if (DEMO_MODE) {
    const nextRev = (demoCache.revs.get(songId) ?? 0) + 1;
    demoCache.scores.set(songId, score);
    demoCache.revs.set(songId, nextRev);
    prepareDemoSongAudioById(songId, score, nextRev);
    return score;
  }
  return scoreRequest(
    `/api/songs/${encodeURIComponent(songId)}/score?reexport=${reexport ? "true" : "false"}`,
    {
      method: "PUT",
      headers: precondition(base),
      body: JSON.stringify(score),
    }
  );
}

/** "bars": up to 4 bars per row (as in the PDF); "two": 2 bars; "bar": one bar; "half": 2 beats per row. */
export type ScoreLayout = "bars" | "two" | "bar" | "half";

export async function fetchRenderSystems(songId: string, layout: ScoreLayout = "bars"): Promise<RenderSystemsPayload> {
  if(offline) return savedPack(songId).layouts[layout];
  if (DEMO_MODE) {
    const cacheKey = `${songId}:${layout}`;
    const existing = demoCache.systems.get(cacheKey);
    if (existing) return existing;
    const payload = await jsonFetch<RenderSystemsPayload>(
      demoAssetUrl(`${encodeURIComponent(songId)}/systems_${layout}.json`)
    );
    demoCache.systems.set(cacheKey, payload);
    return payload;
  }
  let tag = "";
  const systems = await jsonFetch<RenderSystemsPayload>(
    `/api/songs/${encodeURIComponent(songId)}/render-systems?layout=${layout}`,
    undefined, headers => { tag = headers.get("X-Score-Version") ?? ""; }
  );
  if (tag) versions.set(systems, tag);
  return systems;
}

export async function fetchWaveform(songId: string): Promise<WaveformData> {
  if(offline) return savedPack(songId).waveform;
  if (DEMO_MODE) {
    const existing = demoCache.waveforms.get(songId);
    if (existing) return existing;
    const wf = await jsonFetch<WaveformData>(demoAssetUrl(`${encodeURIComponent(songId)}/waveform.json`));
    demoCache.waveforms.set(songId, wf);
    return wf;
  }
  return jsonFetch<WaveformData>(`/api/songs/${encodeURIComponent(songId)}/waveform`);
}

export function uploadAudioJob(
  file: File,
  title: string,
  bpmHint: "auto" | "1x" | "2x"
): Promise<JobState> {
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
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
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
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
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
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
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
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

export async function fetchInstruments(songId: string): Promise<{ available: boolean }> {
  if(offline) return {available:savedPack(songId).instruments};
  if (DEMO_MODE) return Promise.resolve({ available: true });
  return jsonFetch<{ available: boolean }>(`/api/songs/${encodeURIComponent(songId)}/instruments`);
}

export function separateInstruments(songId: string): Promise<JobState> {
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/instruments`, { method: "POST" });
}

/** Separate guitar/bass/vocals/piano (once) and zip every stem as WAV; download when the job is done. */
export function buildStemsPack(songId: string, origin: "bar"|"song"="song"): Promise<JobState> {
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
  return jsonFetch<JobState>(`/api/songs/${encodeURIComponent(songId)}/stems-pack?origin=${origin}`, { method: "POST" });
}

export function removeDrumTrack(songId: string): Promise<JobState> {
  if (DEMO_MODE) return Promise.reject(demoUnsupportedError());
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
  if(pinned(songId)) return savedUrl(songId,track);
  if (DEMO_MODE) return getDemoMediaUrl(songId, track, rev);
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
  if (DEMO_MODE) return getDemoCustomMixUrl(songId, entries, rev);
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
