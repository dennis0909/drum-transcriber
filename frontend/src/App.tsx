import {offline,prepare,entries,pinned,setRevision,setOffline,watchConnection,installShell} from "./offline/storage";
import {Downloads,DownloadButton} from "./offline/Downloads";
import {StagePanel} from "./stage/StagePanel";
import { decision, needsCheck, reviewId } from "./components/review";
import { useSyncExternalStore, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Disc3,
  Drum,
  ExternalLink,
  FileDown,
  Headphones,
  Layers,
  ListMusic,
  Loader2,
  Menu,
  Monitor,
  Music,
  Plus,
  Printer,
  Save,
  Smartphone,
  Undo2,
  Upload,
  XCircle,
} from "lucide-react";
import {
  DEMO_MODE,
  scoreVersion,
  createPlaylist,
  deletePlaylist,
  deleteSong,
  exportUrl,
  fetchDrumKits,
  fetchLibrary,
  fetchRenderSystems,
  type ScoreLayout,
  fetchScore,
  checkSystems,
  activateEdition, availableEditions, editionNames, type Edition,
  retryExport,
  exportFailed,
  fetchSongs,
  fetchWaveform,
  removeDrumTrack,
  saveScore,
  saveSongOrder,
  switchSongDrumKit,
  updatePlaylist,
  uploadDrumTrack,
  buildStemsPack,
  fetchInstruments,
  fetchStemFiles,
  stemFileUrl,
  type StemFile,
  separateInstruments,
  watchJob,
} from "./api/client";
import { BarEditorDrawer } from "./components/BarEditorDrawer";
import { DrumScoreView } from "./components/DrumScoreView";
import { IngestPanel } from "./components/IngestPanel";
import { MultiTrackPlayer } from "./components/MultiTrackPlayer";
import { stepBpmRate } from "./components/playbackRate";
import { SongLibrary } from "./components/SongLibrary";
import { StructureTimeline } from "./components/StructureTimeline";
import { findBarIndexAt, playbackClock } from "./hooks/playbackClock";
import { useDeviceMode } from "./hooks/useIsMobile";
import type {
  BarData,
  DrumKitOption,
  JobState,
  LoopRange,
  PlaylistItem,
  RenderSystemsPayload,
  ScoreDocument,
  SongSummary,
  WaveformData,
} from "./types/score";

const FALLBACK_DRUM_KITS: DrumKitOption[] = [
  { id: "black_pearl", name: "Pearl 錄音室搖滾", subtitle: 'Pearl 22" / Sabian AA·AAX（均衡百搭）' },
  { id: "red_zeppelin", name: "Ludwig 重搖滾", subtitle: 'Ludwig 26" / Pork Pie / Zildjian A·K（厚實猛烈）' },
  { id: "pop_bright", name: "Pearl 清脆流行", subtitle: "亮小鼓 / 收斂延音（Disco / Pop 清晰）" },
];

type Toast = { msg: string; kind: "ok" | "err" };

function errMsg(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

const STEM_LABELS: Record<string, string> = {
  "01_drums": "鼓",
  "02_guitar": "吉他",
  "03_bass": "貝斯",
  "04_vocals": "人聲",
  "05_piano": "鋼琴 / 鍵盤",
  "06_other": "其他",
  "07_backing_no_drums": "無鼓伴奏",
  "08_transcribed_drums": "採譜合成鼓",
  "09_metronome": "節拍器（四分、第 1 拍重音）",
  "drum_parts-kick": "鼓組：大鼓",
  "drum_parts-snare": "鼓組：小鼓",
  "drum_parts-toms": "鼓組：桶鼓",
  "drum_parts-hh": "鼓組：Hi-Hat",
  "drum_parts-ride": "鼓組：Ride",
  "drum_parts-crash": "鼓組：Crash",
};

function StemFilesDialog({
  songId,
  instrumentsProgress,
  refreshKey,
  stemsJob,
  onSeparateInstruments,
  onStemsPack,
  onClose,
}: {
  songId: string;
  instrumentsProgress: number | null;
  refreshKey: number;
  stemsJob: JobState | null;
  onSeparateInstruments: () => void;
  onStemsPack: (origin: "bar"|"song") => void;
  onClose: () => void;
}) {
  const [packOrigin,setPackOrigin]=useState<"bar"|"song">("song");
  const [data, setData] = useState<{ instruments_ready: boolean; files: StemFile[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setError(null);
    fetchStemFiles(songId)
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(errMsg(e, "讀取分軌清單失敗")));
    return () => {
      alive = false;
    };
  }, [songId, refreshKey]);
  const packing = stemsJob !== null && (stemsJob.status === "queued" || stemsJob.status === "running");
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-black/60" onClick={onClose} aria-hidden="true" />
      <div className="relative w-full max-w-md max-h-[85dvh] overflow-y-auto rounded-2xl bg-[#0d1526] border border-slate-700 shadow-2xl p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-violet-300" />
            WAV 分軌下載
          </h3>
          <button type="button" onClick={onClose} className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 cursor-pointer" aria-label="關閉">
            <XCircle className="w-5 h-5" />
          </button>
        </div>
        <p className="text-[11px] text-slate-400">單檔以原曲零秒對齊。ZIP 可另選第一小節，會裁掉前導，請搭配同一起點的 MIDI。</p>
        {data && !data.instruments_ready && (
          <div className="flex items-center justify-between gap-2 rounded-xl border border-dashed border-slate-700 p-2.5">
            <span className="text-[11px] text-slate-400">吉他、貝斯、人聲、鋼琴還沒分離（約 40 秒）。</span>
            <button
              type="button"
              onClick={onSeparateInstruments}
              disabled={instrumentsProgress !== null}
              className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-violet-500 hover:bg-violet-400 text-white text-[11px] font-bold cursor-pointer disabled:opacity-70 disabled:cursor-wait"
            >
              {instrumentsProgress !== null && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
              {instrumentsProgress !== null ? `分離中 ${Math.round(instrumentsProgress * 100)}%` : "分離樂器"}
            </button>
          </div>
        )}
        {error && <p className="text-xs text-rose-300">{error}</p>}
        {!data && !error && <p className="text-xs text-slate-400 flex items-center gap-2"><Loader2 className="w-3.5 h-3.5 animate-spin" />讀取中...</p>}
        {data && (
          <ul className="divide-y divide-slate-800 rounded-xl border border-slate-800">
            {data.files.map((f) => (
              <li key={f.key} className="flex items-center justify-between gap-2 px-3 py-2">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-100 truncate">{STEM_LABELS[f.key] ?? f.name}</div>
                  <div className="text-[10px] text-slate-500 font-mono truncate">{f.name} · {(f.size / 1e6).toFixed(1)} MB</div>
                </div>
                <a
                  href={stemFileUrl(songId, f.key)}
                  className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-sky-300"
                >
                  <FileDown className="w-3.5 h-3.5" />
                  下載
                </a>
              </li>
            ))}
          </ul>
        )}
        <label className="flex items-center gap-3 text-sm">ZIP 起點
          <select className="tool" disabled={packing} value={packOrigin} onChange={e=>setPackOrigin(e.target.value==="bar"?"bar":"song")}>
            <option value="song">原曲零秒</option><option value="bar">第一小節</option>
          </select>
        </label>
        <button
          type="button"
          onClick={()=>onStemsPack(packOrigin)}
          disabled={packing}
          className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 cursor-pointer disabled:opacity-60 disabled:cursor-wait"
        >
          {packing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Layers className="w-3.5 h-3.5" />}
          {packing ? `打包中 ${Math.round((stemsJob?.progress ?? 0) * 100)}%` : "全部打包成一個 zip 下載"}
        </button>
      </div>
    </div>
  );
}

function ExportMenu({
  lead,
  songId,
  compact,
  stemsJob,
  onOpenStems,
}: {
  lead: number;
  songId: string;
  compact: boolean;
  stemsJob: JobState | null;
  onOpenStems: () => void;
}) {
  const [open, setOpen] = useState(false);
  const packing = stemsJob !== null && (stemsJob.status === "queued" || stemsJob.status === "running");
  const item =
    "flex items-center gap-2 px-3 py-2 text-xs text-slate-200 hover:bg-slate-800 rounded-lg whitespace-nowrap";
  return (
    <div className="relative flex items-center gap-1.5">
      <a
        href={exportUrl(songId, "pdf", true)}
        className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold shadow-lg shadow-sky-500/20 transition"
      >
        <FileDown className="w-4 h-4" />
        {compact ? "PDF" : "下載 PDF"}
      </a>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1 px-2.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 cursor-pointer"
      >
        {packing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
        匯出
        <ChevronDown className="w-3.5 h-3.5" />
      </button>
      {open && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} aria-hidden="true" />
          <div className="absolute right-0 top-full mt-1.5 z-50 min-w-[190px] p-1.5 rounded-xl bg-slate-900 border border-slate-700 shadow-2xl" onClick={() => setOpen(false)}>
            <a href={exportUrl(songId, "pdf", false)} target="_blank" rel="noreferrer" className={item}>
              <ExternalLink className="w-3.5 h-3.5 text-slate-400" />
              預覽 PDF
            </a>
            <a href={exportUrl(songId, "midi", true)} className={item}>
              <Music className="w-3.5 h-3.5 text-amber-300" />
              MIDI · 原曲起點（保留 {lead.toFixed(3)} 秒前導）
            </a>
            <a href={exportUrl(songId, "midi", true) + "&origin=bar"} className={item}>
              <Music className="w-3.5 h-3.5 text-amber-300" />
              MIDI · 第 1 小節起點（編曲）
            </a>
            <a href={exportUrl(songId, "compare_mp3", true)} className={item}>
              <Headphones className="w-3.5 h-3.5 text-emerald-300" />
              對照 MP3（左原曲 / 右採譜）
            </a>
            <button type="button" onClick={onOpenStems} className={`${item} w-full text-left cursor-pointer`}>
              <Layers className="w-3.5 h-3.5 text-violet-300" />
              {packing ? `WAV 分軌（打包中 ${Math.round((stemsJob?.progress ?? 0) * 100)}%）` : "WAV 分軌（鼓 / 吉他 / 貝斯 / 人聲…）"}
            </button>
          </div>
        </>
      )}
    </div>
  );
}

function DrumTrackControl({
  attachedLabel,
  job,
  compact,
  onUpload,
  onRemove,
}: {
  attachedLabel?: string;
  job: JobState | null;
  compact: boolean;
  onUpload: (file: File) => void;
  onRemove: () => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  if (job && (job.status === "queued" || job.status === "running")) {
    return (
      <span
        className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-xl bg-violet-500/15 border border-violet-500/40 text-[11px] font-semibold text-violet-200"
        title={job.message}
      >
        <Disc3 className="w-3.5 h-3.5 animate-spin" />
        鼓軌採譜 {Math.round(job.progress * 100)}%
      </span>
    );
  }
  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept="audio/*,.mp3,.wav,.m4a,.flac,.ogg,.opus,.aac"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) onUpload(file);
        }}
      />
      {attachedLabel ? (
        <div className="inline-flex items-center rounded-xl border border-emerald-500/40 bg-emerald-500/10 text-[11px] font-semibold text-emerald-200">
          <span className="inline-flex items-center gap-1 px-2.5 py-2" title={attachedLabel}>
            <Drum className="w-3.5 h-3.5" />
            {compact ? "鼓軌" : "原始鼓軌採譜"}
          </span>
          <button
            type="button"
            onClick={onRemove}
            className="inline-flex items-center gap-1 px-2 py-2 border-l border-emerald-500/30 hover:text-white cursor-pointer"
            title="改回 AI 分軌採譜"
          >
            <Undo2 className="w-3.5 h-3.5" />
            {!compact && "改回"}
          </button>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 cursor-pointer"
          title="上傳這首歌的原始鼓軌（鼓組分軌或鼓 bus），用乾淨的鼓重新採譜；播放與對照仍用原曲"
        >
          <Upload className="w-3.5 h-3.5" />
          {compact ? "鼓軌" : "上傳原始鼓軌"}
        </button>
      )}
    </>
  );
}

export function App() {
  useSyncExternalStore(watchConnection,()=>offline);
  const { isMobileViewport, isMobileUI, layoutPref, setLayoutPref } = useDeviceMode();
  const [libraryOpen, setLibraryOpen] = useState(false);

  const [songs, setSongs] = useState<SongSummary[]>([]);
  const [playlists, setPlaylists] = useState<PlaylistItem[]>([]);
  const [activePlaylistId, setActivePlaylistId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showIngest, setShowIngest] = useState(false);

  const [score, setScore] = useState<ScoreDocument | null>(null);
  const [systemsPayload, setSystemsPayload] = useState<RenderSystemsPayload | null>(null);
  const [scoreLayout, setScoreLayout] = useState<ScoreLayout>(() => {
    let v;
    try { v = localStorage.getItem("scoreLayout") } catch { /* private browsing */ }
    if (v==="bars" || v==="two" || v==="bar" || v==="half") return v;
    return window.innerWidth < 620 ? "bar" : isMobileUI ? "two" : "bars";
  });
  const scoreLayoutRef = useRef(scoreLayout);
  scoreLayoutRef.current = scoreLayout;
  const [waveformMissing, setWaveformMissing] = useState(false);
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [loadingSong, setLoadingSong] = useState(false);

  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [bpmMultiplier, setBpmMultiplier] = useState<1 | 2>(1);
  const [loopRange, setLoopRange] = useState<LoopRange | null>(null);
  const [loopPendingStart, setLoopPendingStart] = useState<number | null>(null);
  const [seekRequest, setSeekRequest] = useState<{ sec: number; seq: number } | null>(null);
  const [playRequestSeq, setPlayRequestSeq] = useState(0);
  const [focusedBar, setFocusedBar] = useState<number | null>(null);
  const [scrollRequest, setScrollRequest] = useState<{ bar: number; seq: number } | null>(null);
  const [stage,setStage]=useState(false);
  const [practiceOnly,setPracticeOnly]=useState(false);
  const [reviewChange,redrawReview]=useState(0);
  const [reviewPos, setReviewPos] = useState(0);

  const [editingBarNum, setEditingBarNum] = useState<number | null>(null);
  const [drafts, setDrafts] = useState<Record<number, BarData>>({});
  const [savingBars, setSavingBars] = useState(false);
  const [synthRev, setSynthRev] = useState(0);
  const [drumKits, setDrumKits] = useState<DrumKitOption[]>(FALLBACK_DRUM_KITS);
  const [switchingKit, setSwitchingKit] = useState(false);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [toast, setToast] = useState<Toast | null>(null);
  const [drumJob, setDrumJob] = useState<JobState | null>(null);
  const [stemsJob, setStemsJob] = useState<JobState | null>(null);
  const [instrumentsReady, setInstrumentsReady] = useState(false);
  const [instrumentsJob, setInstrumentsJob] = useState<JobState | null>(null);
  const [stemsDialogOpen, setStemsDialogOpen] = useState(false);
  const [stemsListRev, setStemsListRev] = useState(0);
  const selectedIdRef = useRef<string | null>(null);
  selectedIdRef.current = selectedId;

  const session = useRef(0);
  const dirtyCount = Object.keys(drafts).length;
  const dirtyRef = useRef(0);
  dirtyRef.current = dirtyCount;
  const editRevision = useRef(new Map<number, number>());
  const pendingSave = useRef(false);
  const confirmDiscardDrafts = useCallback(() => {
    const count = dirtyRef.current;
    return count === 0 || window.confirm(`有 ${count} 個小節的修改尚未儲存，確定要放棄嗎？`);
  }, []);
  const layoutSeq = useRef(0);
  const writing = useRef(false);
  const [refreshNeeded, setRefreshNeeded] = useState(false);
  const changeScoreLayout = useCallback(
    async (layout: ScoreLayout) => {
      if (writing.current || !score) return;
      const request = ++layoutSeq.current;

      const songId = selectedIdRef.current;
      if (!songId) return;
      try {
        const sys = await fetchRenderSystems(songId, layout);
        if (request !== layoutSeq.current || selectedIdRef.current !== songId) return;
        setSystemsPayload(checkSystems(score, sys));
        setScoreLayout(layout);
        try { localStorage.setItem("scoreLayout", layout) } catch { /* in-memory only */ }
      } catch {
        if (request === layoutSeq.current && selectedIdRef.current === songId)
          setToast({msg:"無法切換排版，保留目前譜面。",kind:"err"});
      }
    },
    [score]
  );

  const notify = useCallback((msg: string, kind: Toast["kind"] = "ok") => setToast({ msg, kind }), []);

  const clearTransport = useCallback(() => {
    setSeekRequest(null);
    setPlayRequestSeq(0);
    setScrollRequest(null);
    setLoopRange(null);
    setLoopPendingStart(null);
    playbackClock.set(0);
  }, []);

  function openIngest() {
    if (writing.current) return;
    ++session.current;
    setLoadingSong(false);
    clearTransport();
    setShowIngest(true);
  }

  const loadSongDetails = useCallback(
    async (songId: string) => {
      if (writing.current || !confirmDiscardDrafts()) return;
      const ticket = ++session.current;
      ++layoutSeq.current;
      clearTransport();
      setLoadingSong(true);
      setStemsDialogOpen(false);
      setShowIngest(false);
      try {
        if(offline) await prepare(songId,undefined,()=>ticket===session.current);
        if(ticket!==session.current) return;
        const [sc, sys] = await Promise.all([
          fetchScore(songId),
          fetchRenderSystems(songId, scoreLayoutRef.current),
        ]);
        if (ticket !== session.current) return;
        checkSystems(sc, sys);
        const tag=scoreVersion(sc);
        if(!offline && tag && !DEMO_MODE){
          await prepare(songId,tag,()=>ticket===session.current).catch(()=>undefined);
          if(ticket!==session.current) return;
        }
        setRevision(songId,tag);
        setSelectedId(songId);
        setScore(sc);
        setSystemsPayload(sys);
        setWaveform(null);
        setWaveformMissing(false);
        setInstrumentsReady(false);
        setRefreshNeeded(exportFailed(sc));
        setPlaybackRate(1);
        setEditingBarNum(null);
        editRevision.current.clear();
        setDrafts({});
        setFocusedBar(null);
        setReviewPos(0);
        playbackClock.set(0);
        void fetchWaveform(songId).then(wf => {
          if (ticket === session.current) setWaveform(wf);
        }).catch(() => {
          if (ticket === session.current) setWaveformMissing(true);
        });
        void fetchInstruments(songId).then(inst => {
          if (ticket === session.current) setInstrumentsReady(inst.available);
        }).catch(() => undefined);
      } catch (err) {
        if (ticket === session.current) notify(errMsg(err, "載入歌曲資料失敗"), "err");
      } finally {
        if (ticket === session.current) setLoadingSong(false);
      }
    },
    [notify, confirmDiscardDrafts, clearTransport]
  );

  const refreshLibrary = useCallback(
    async (preferId?: string) => {
      const ticket = session.current;
      const local=offline;
      const [list, lib] = await Promise.all([fetchSongs(), fetchLibrary().catch(() => ({ song_order: [], playlists: [] }))]);
      if (ticket !== session.current || writing.current || local!==offline) return;
      setLibraryError(null);
      setActivePlaylistId(id=>lib.playlists.some(p=>p.id===id)?id:null);
      setSongs(list);
      setPlaylists(lib.playlists);
      const target = preferId ?? selectedIdRef.current ?? list[0]?.id ?? null;
      if(local && selectedIdRef.current && !list.some(s=>s.id===selectedIdRef.current) && dirtyRef.current){
        notify("目前曲目未下載。已保留修譜草稿，請在恢復連線後儲存。","err");
        return;
      }
      if (target && list.some((s) => s.id === target)) {
        if (target === selectedIdRef.current && (!local || pinned(target) || dirtyRef.current)) setShowIngest(false);
        else await loadSongDetails(target);
      } else if(!dirtyRef.current && list.length){
        await loadSongDetails(list[0].id);
      } else if (!dirtyRef.current && list.length === 0) {
        setSelectedId(null);
        setScore(null);
        setShowIngest(true);
      }
    },
    [loadSongDetails,notify]
  );

  useEffect(() => {
    let closed=false, generation=0;
    const abort=new AbortController();
    function refresh(){
      void refreshLibrary().catch(e=>{
        if(!closed) setLibraryError(errMsg(e,"無法讀取曲庫。"));
      });
    }
    async function disconnect(){
      if(offline || DEMO_MODE) return;
      const seq=++generation;
      const copies=await entries().catch(()=>[]);
      if(closed || seq!==generation || (!copies.length && navigator.onLine)) return;
      setOffline(true);
      setStage(false);
      setStemsDialogOpen(false);
      refresh();
    }
    async function reconnect(){
      if(!navigator.onLine || DEMO_MODE) return;
      if(!offline){generation++;return}
      const seq=++generation;
      try{
        const response=await fetch("/api/songs",{cache:"no-store",signal:AbortSignal.timeout(5000)});
        if(!response.ok || !Array.isArray(await response.json()) || seq!==generation || closed) return;
        setOffline(false);
        refresh();
      }catch{ /* Keep the active download until the library responds. */ }
    }
    // Wi-Fi can stay up while the host Mac goes to sleep.
    async function checkHost(){
      if(offline) return reconnect();
      if(DEMO_MODE || closed || document.hidden || !navigator.onLine) return;
      const id=selectedIdRef.current;
      if(!id || !pinned(id)) return;
      const seq=generation;
      try{
        const res=await fetch("/api/health",{cache:"no-store",signal:AbortSignal.timeout(4000)});
        if(res.status!==503) return;
      }catch{ /* Probe failed, keep the matching local audio. */ }
      if(!closed && seq===generation) void disconnect();
    }
    function copiesChanged(){ if(offline) refresh() }
    window.addEventListener("offline",disconnect);
    window.addEventListener("df-unreachable",disconnect);
    window.addEventListener("df-copies",copiesChanged);
    window.addEventListener("online",reconnect);
    window.addEventListener("focus",checkHost);
    const interval=window.setInterval(checkHost,15000);
    // Upgrade the cached application for existing downloads without redownloading audio.
    if(!DEMO_MODE && !offline){
      void entries().then(rows=>{
        if(!closed && rows.length) return installShell(abort.signal);
      }).catch(()=>undefined);
    }
    refresh();
    void fetchDrumKits()
      .then((kits) => {
        if (kits.length > 0) setDrumKits(kits);
      })
      .catch(() => undefined);
    return ()=>{
      closed=true;
      abort.abort();
      clearInterval(interval);
      window.removeEventListener("offline",disconnect);
      window.removeEventListener("df-unreachable",disconnect);
      window.removeEventListener("df-copies",copiesChanged);
      window.removeEventListener("online",reconnect);
      window.removeEventListener("focus",checkHost);
    };
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), toast.kind === "err" ? 6000 : 4000);
    return () => window.clearTimeout(t);
  }, [toast]);

  async function handleSelectSong(id: string) {
    if (writing.current) return;
    setPracticeOnly(false);
    if (id === selectedId) {
      if (loadingSong) {
        ++session.current;
        setLoadingSong(false);
      }
      setShowIngest(false);
      return;
    }
    await loadSongDetails(id);
  }

  async function handleDeleteSong(id: string, title: string) {
    if (writing.current || loadingSong || (id === selectedId && !confirmDiscardDrafts())) return;
    if (!window.confirm(`確定要刪除《${title}》的所有分析檔與鼓譜嗎？`)) return;
    await deleteSong(id);
    const nextList = await fetchSongs();
    setSongs(nextList);
    setPlaylists((prev) => prev.map((pl) => ({ ...pl, song_ids: pl.song_ids.filter((sid) => sid !== id) })));
    if (selectedIdRef.current === id) {
      const nextId = nextList[0]?.id ?? null;
      setSelectedId(null);
      setScore(null);
      setDrafts({});
      dirtyRef.current = 0;
      if (nextId) {
        await loadSongDetails(nextId);
      } else {
        setScore(null);
        setSystemsPayload(null);
        setWaveform(null);
        setShowIngest(true);
      }
    }
    notify(`已刪除《${title}》`);
  }

  async function handleCreatePlaylist(name: string, initialSongIds: string[] = []) {
    try {
      const created = await createPlaylist(name, initialSongIds);
      setPlaylists((prev) => [...prev, created]);
      setActivePlaylistId(created.id);
      notify(`已建立播放清單「${created.name}」`);
    } catch (err) {
      notify(errMsg(err, "建立播放清單失敗"), "err");
    }
  }

  const orderTail=useRef(Promise.resolve());
  const revisions=useRef(new Map<string,number>());
  function serializeOrder<T>(write:()=>Promise<T>){
    const result=orderTail.current.then(write);
    orderTail.current=result.then(()=>{},()=>{});
    return result;
  }
  function newRevision(key:string){
    const v=(revisions.current.get(key)??0)+1;
    revisions.current.set(key,v);
    return ()=>revisions.current.get(key)===v;
  }
  async function handleRenamePlaylist(playlistId: string, name: string) {
    const prevPlaylists = playlists;
    setPlaylists((prev) => prev.map((pl) => (pl.id === playlistId ? { ...pl, name } : pl)));
    try {
      const updated = await serializeOrder(()=>updatePlaylist(playlistId, { name }));
      setPlaylists((prev) => prev.map((pl) => (pl.id === playlistId ? updated : pl)));
      notify(`已更名為「${updated.name}」`);
    } catch (err) {
      setPlaylists(prevPlaylists);
      notify(errMsg(err, "重新命名失敗"), "err");
    }
  }

  async function handleDeletePlaylist(playlistId: string, name: string) {
    if (!window.confirm(`確定要刪除播放清單「${name}」嗎？（不會刪除任何歌曲檔案）`)) return;
    try {
      await serializeOrder(()=>deletePlaylist(playlistId));
      setPlaylists((prev) => prev.filter((pl) => pl.id !== playlistId));
      if (activePlaylistId === playlistId) setActivePlaylistId(null);
      notify(`已刪除播放清單「${name}」`);
    } catch (err) {
      notify(errMsg(err, "刪除播放清單失敗"), "err");
    }
  }

  async function handleUpdatePlaylistSongs(playlistId: string, songIds: string[]) {
    const latest = newRevision("list/"+playlistId);
    setPlaylists(prev=>prev.map(pl=>pl.id===playlistId?{...pl,song_ids:songIds}:pl));
    try {
      const updated=await serializeOrder(()=>updatePlaylist(playlistId,{song_ids:songIds}));
      if(latest()) setPlaylists(prev=>prev.map(pl=>pl.id===playlistId?updated:pl));
    } catch(err) {
      const lib=await fetchLibrary().catch(()=>null);
      if(latest() && lib) setPlaylists(prev=>prev.map(pl=>pl.id===playlistId?lib.playlists.find(x=>x.id===pl.id)??pl:pl));
      notify(errMsg(err,"清單未同步，請重新載入確認"),"err");
    }
  }

  async function handleReorderSongs(orderedSongIds: string[]) {
    if (activePlaylistId !== null) {
      await handleUpdatePlaylistSongs(activePlaylistId, orderedSongIds);
      return;
    }
    const latest = newRevision("library");
    const byId = new Map(songs.map((s) => [s.id, s]));
    const seen = new Set<string>();
    const nextSongs: SongSummary[] = [];
    for (const id of orderedSongIds) {
      const item = byId.get(id);
      if (item && !seen.has(id)) {
        nextSongs.push(item);
        seen.add(id);
      }
    }
    for (const item of songs) {
      if (!seen.has(item.id)) nextSongs.push(item);
    }
    setSongs(nextSongs);
    try {
      await serializeOrder(()=>saveSongOrder(orderedSongIds));
    } catch (err) {
      const list=await fetchSongs().catch(()=>null);
      if(latest() && list) setSongs(list);
      notify(errMsg(err, "儲存曲目順序失敗"), "err");
    }
  }

  const seekTo = useCallback((sec: number) => {
    setSeekRequest((prev) => ({ sec, seq: (prev?.seq ?? 0) + 1 }));
    playbackClock.set(sec);
  }, []);

  const handleLoopBar = useCallback(
    (bar: BarData, slow: boolean) => {
      setLoopRange({ startBar: bar.bar, endBar: bar.bar, startSec: bar.start_sec, endSec: bar.end_sec });
      setLoopPendingStart(null);
      setFocusedBar(bar.bar);
      if (slow) setPlaybackRate(0.6);
      seekTo(bar.start_sec);
      setPlayRequestSeq((s) => s + 1);
    },
    [seekTo]
  );

  const barsByNum = useMemo(() => new Map((score?.bars ?? []).map((b) => [b.bar, b])), [score]);
  const reviewBars = useMemo(() => (score?.bars ?? []).filter(b=>needsCheck(b) && !decision(selectedId??"",b)),[score,selectedId,reviewChange]);
  const inspecting=barsByNum.get(focusedBar??-1);
  function decide(b:BarData, value:string){
    if(!selectedId) return;
    try{
      const key=reviewId(selectedId,b);
      if(value) localStorage.setItem(key,value); else localStorage.removeItem(key);
      redrawReview(i=>i+1);
      setReviewPos(0);
      if(value && reviewBars.length>1){
        const next=reviewBars.find(x=>x.bar>b.bar) ?? reviewBars.find(x=>x.bar!==b.bar);
        if(next) goToBar(next.bar);
      }
    }catch { notify("此瀏覽器無法保存覆核狀態。","err") }
  }

  const loopBetween = useCallback(
    (a: number, b: number): LoopRange | null => {
      const lo = barsByNum.get(Math.min(a, b));
      const hi = barsByNum.get(Math.max(a, b));
      return lo && hi ? { startBar: lo.bar, endBar: hi.bar, startSec: lo.start_sec, endSec: hi.end_sec } : null;
    },
    [barsByNum]
  );

  const clearLoop = useCallback(() => {
    setLoopRange(null);
    setLoopPendingStart(null);
  }, []);

  const handleSelectBar = useCallback(
    (barNum: number, extendLoop: boolean) => {
      if (extendLoop) {
        const range = loopBetween(loopRange?.startBar ?? loopPendingStart ?? focusedBar ?? barNum, barNum);
        if (range) {
          setLoopRange(range);
          setLoopPendingStart(null);
        }
      }
      setFocusedBar(barNum);
    },
    [loopRange, loopPendingStart, focusedBar, loopBetween]
  );

  /** A starts a new loop (or moves the start of the current one); B closes it. */
  const handleSetLoopPoint = useCallback(
    (point: "A" | "B", barNum: number) => {
      if (point === "A") {
        if (loopRange && barNum <= loopRange.endBar) {
          setLoopRange(loopBetween(barNum, loopRange.endBar));
        } else {
          setLoopRange(null);
          setLoopPendingStart(barNum);
        }
        return;
      }
      const start = loopPendingStart ?? loopRange?.startBar;
      if (start === undefined) return;
      setLoopRange(loopBetween(start, barNum));
      setLoopPendingStart(null);
    },
    [loopRange, loopPendingStart, loopBetween]
  );

  const goToBar = useCallback(
    (barNum: number) => {
      const bar = barsByNum.get(barNum);
      if (!bar) return;
      setFocusedBar(barNum);
      seekTo(bar.start_sec);
      setScrollRequest((prev) => ({ bar: barNum, seq: (prev?.seq ?? 0) + 1 }));
    },
    [barsByNum, seekTo]
  );

  const openEditor = useCallback(
    (barNum: number) => {
      if (offline || (writing.current && !pendingSave.current)) return;
      setEditingBarNum(barNum);
      setFocusedBar(barNum);
      setScrollRequest((prev) => ({ bar: barNum, seq: (prev?.seq ?? 0) + 1 }));
    },
    []
  );

  const stepReview = useCallback(
    (dir: 1 | -1) => {
      if (!reviewBars.length) return;
      let pos = reviewPos;
      if (pos === 0) {
        const nowBar = score ? score.bars[Math.max(0, findBarIndexAt(score.bars, playbackClock.get()))]?.bar ?? 0 : 0;
        const idx = dir === 1 ? reviewBars.findIndex((b) => b.bar >= nowBar) : -1;
        pos = dir === 1 ? (idx >= 0 ? idx + 1 : 1) : reviewBars.length;
      } else {
        pos = ((pos - 1 + dir + reviewBars.length) % reviewBars.length) + 1;
      }
      setReviewPos(pos);
      goToBar(reviewBars[pos - 1].bar);
    },
    [reviewBars, reviewPos, score, goToBar]
  );

  function currentBarNum(): number | null {
    if (focusedBar !== null) return focusedBar;
    if (!score) return null;
    const idx = findBarIndexAt(score.bars, playbackClock.get());
    return idx >= 0 ? score.bars[idx].bar : null;
  }

  const handleDraftChange = useCallback((updated: BarData) => {
    const n = updated.bar;
    editRevision.current.set(n, (editRevision.current.get(n) ?? 0) + 1);
    // Undo during PUT is still an edit against the *next* baseline.
    const clean = !pendingSave.current && JSON.stringify(updated) === JSON.stringify(barsByNum.get(n));
    setDrafts(prev => {
      const next = { ...prev, [n]: updated };
      if (clean) delete next[n];
      return next;
    });
  }, [barsByNum]);

  function handleEditorNavigate(delta: -1 | 1) {
    if (!score || editingBarNum === null) return;
    const next = Math.min(score.bars.length, Math.max(1, editingBarNum + delta));
    openEditor(next);
  }

  const edition = score?.meta.models_used.score_edition;
  const [changingEdition, setChangingEdition] = useState(false);
  async function toggleEdition(next: Edition) {
    if (!score || !selectedId || dirtyRef.current || editingBarNum !== null ||
        loadingSong || writing.current || refreshNeeded || stage) return;
    if (next === edition || !availableEditions(score).includes(next)) return;
    setChangingEdition(true);
    clearTransport();
    setFocusedBar(null);
    setReviewPos(0);
    try {
      await persistScore(() => activateEdition(selectedId, next, score), false);
    } finally {
      setChangingEdition(false);
    }
  }

  async function handleSaveAll() {
    if (!score || !selectedId || !dirtyCount || loadingSong || writing.current) return;
    const nextBars = score.bars.map(b => drafts[b.bar] ?? b);
    await persistScore(() => saveScore(selectedId, { ...score, bars: nextBars }, score), true);
  }

  async function persistScore(request: () => Promise<ScoreDocument>, editing: boolean) {
    if (!selectedId || writing.current || loadingSong) return;
    writing.current = true;
    pendingSave.current = editing;
    const submitted = new Map(editRevision.current);
    function reconcile(base: ScoreDocument, committed: boolean) {
      pendingSave.current = false;
      const revisions = new Map(editRevision.current);
      setDrafts(current => {
        const remaining = { ...current };
        for (const b of base.bars) {
          const n = b.bar;
          if (!remaining[n]) continue;
          if ((committed && revisions.get(n) === submitted.get(n)) ||
              JSON.stringify(remaining[n]) === JSON.stringify(b)) delete remaining[n];
        }
        return remaining;
      });
    }
    ++layoutSeq.current;
    setSavingBars(true);
    try {
      const saved = await request();
      setRevision(selectedId,scoreVersion(saved));
      setScore(saved);
      if (editing) reconcile(saved, true);
      setSynthRev(r => r + 1);
      setRefreshNeeded(exportFailed(saved));
      try {
        const sys = await fetchRenderSystems(selectedId, scoreLayoutRef.current);
        setSystemsPayload(checkSystems(saved, sys));
      } catch {
        setSystemsPayload(null);
        setRefreshNeeded(true);
        notify("譜已儲存，重繪失敗，請重試。", "err");
        return;
      }
      if (exportFailed(saved)) { clearTransport(); notify("譜已儲存，請重試匯出後再播放。", "err"); }
      else notify(DEMO_MODE ? "修改已套用於本次瀏覽器" : "譜面與匯出已更新");
    } catch (err) {
      if (editing && score) reconcile(score, false);
      notify(errMsg(err, editing ? "儲存失敗" : "重新匯出失敗"), "err");
    } finally {
      pendingSave.current = false;
      writing.current = false;
      setSavingBars(false);
    }
  }

  function followDrumJob(job: JobState, songId: string) {
    setDrumJob(job);
    watchJob(job.job_id, (next) => {
      setDrumJob(next);
      if (next.status === "done") {
        setDrumJob(null);
        notify(next.message);
        setSynthRev((r) => r + 1);
        if (selectedIdRef.current === songId) void loadSongDetails(songId);
      } else if (next.status === "error") {
        setDrumJob(null);
        notify(next.error || next.message, "err");
      }
    });
  }

  async function handleSeparateInstruments() {
    const songId = selectedId;
    if (!songId) return;
    try {
      const job = await separateInstruments(songId);
      setInstrumentsJob(job);
      watchJob(job.job_id, (next) => {
        setInstrumentsJob(next);
        if (next.status === "done") {
          setInstrumentsJob(null);
          if (selectedIdRef.current === songId) setInstrumentsReady(true);
          setStemsListRev((r) => r + 1);
          notify(next.message);
        } else if (next.status === "error") {
          setInstrumentsJob(null);
          notify(next.error || next.message, "err");
        }
      });
    } catch (err) {
      notify(errMsg(err, "分離樂器失敗"), "err");
    }
  }

  async function handleStemsPack(origin:"bar"|"song") {
    const songId = selectedId;
    if (!songId) return;
    try {
      const job = await buildStemsPack(songId,origin);
      setStemsJob(job);
      watchJob(job.job_id, (next) => {
        setStemsJob(next);
        if (next.status === "done") {
          setStemsJob(null);
          if (selectedIdRef.current === songId) setInstrumentsReady(true);
          notify("WAV 分軌包已完成，開始下載");
          window.location.href = exportUrl(songId, "stems_pack", true)+"&origin="+origin;
        } else if (next.status === "error") {
          setStemsJob(null);
          notify(next.error || next.message, "err");
        }
      });
    } catch (err) {
      notify(errMsg(err, "WAV 分軌包失敗"), "err");
    }
  }

  async function handleUploadDrumTrack(file: File) {
    if (!selectedId || writing.current || loadingSong) return;
    if (!window.confirm(`用「${file.name}」重新採譜會覆蓋這首歌目前的鼓譜（包含手動修改與未儲存的小節）。確定繼續？`)) return;
    try {
      followDrumJob(await uploadDrumTrack(selectedId, file), selectedId);
    } catch (err) {
      notify(errMsg(err, "上傳原始鼓軌失敗"), "err");
    }
  }

  async function handleRemoveDrumTrack() {
    if (!selectedId || writing.current || loadingSong) return;
    if (!window.confirm("改回 AI 分軌採譜？會重新產生鼓譜（覆蓋手動修改）。")) return;
    try {
      followDrumJob(await removeDrumTrack(selectedId), selectedId);
    } catch (err) {
      notify(errMsg(err, "改回 AI 分軌失敗"), "err");
    }
  }

  async function handleSwitchDrumKit(kitId: string) {
    if (!selectedId || !score || loadingSong || writing.current || refreshNeeded) return;
    if ((score.meta.drum_kit || "black_pearl") === kitId) return;
    writing.current = true;
    setSwitchingKit(true);
    try {
      ++layoutSeq.current;
      const next=await switchSongDrumKit(selectedId, kitId, score);
      setRevision(selectedId,scoreVersion(next));
      setScore(next);
      setSynthRev((r) => r + 1);
      notify(`已切換為「${drumKits.find((k) => k.id === kitId)?.name ?? kitId}」鼓組音色`);
    } catch (err) {
      setRefreshNeeded(true);
      notify(errMsg(err, "切換鼓組音色失敗"), "err");
    } finally {
      writing.current = false;
      setSwitchingKit(false);
    }
  }

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!score || showIngest || loadingSong || e.isComposing || e.defaultPrevented ||
          document.querySelector('dialog[open], [aria-modal="true"]') || (e.target as HTMLElement)?.isContentEditable) return;
      const tag = (document.activeElement?.tagName || "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === "j" || key === "k") {
        e.preventDefault();
        stepReview(key === "j" ? 1 : -1);
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const delta = e.key === "ArrowRight" ? 1 : -1;
        if (editingBarNum !== null) {
          handleEditorNavigate(delta);
        } else if (!e.shiftKey) {
          setPlaybackRate(rate => stepBpmRate(rate, delta, score.meta.primary_bpm * bpmMultiplier));
        } else {
          const cur = currentBarNum() ?? 1;
          goToBar(Math.min(score.bars.length, Math.max(1, cur + delta)));
        }
      } else if (key === "l") {
        const n = currentBarNum();
        const bar = n !== null ? barsByNum.get(n) : undefined;
        if (bar) handleLoopBar(bar, false);
      } else if (key === "e") {
        const n = currentBarNum();
        if (n !== null) openEditor(n);
      } else if (e.key === "Escape") {
        if (editingBarNum !== null) setEditingBarNum(null);
        else if (loopRange || loopPendingStart !== null) clearLoop();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const editingBar = editingBarNum !== null ? drafts[editingBarNum] ?? barsByNum.get(editingBarNum) ?? null : null;
  const dirtyBars = useMemo(() => new Set(Object.keys(drafts).map(Number)), [drafts]);
  const activePlaylist = playlists.find((p) => p.id === activePlaylistId) ?? null;
  const songIdsSet = new Set(songs.map((s) => s.id));
  const activeQueueIds = activePlaylist ? activePlaylist.song_ids.filter((id) => songIdsSet.has(id)) : songs.map((s) => s.id);
  const queueIndex = selectedId ? activeQueueIds.indexOf(selectedId) : -1;
  const showWorkbench = !showIngest && !!selectedId && !!score && !loadingSong;

  const editorPanel = editingBar && score && selectedId && (
    <BarEditorDrawer
      bar={editingBar}
      score={score} saved={barsByNum.get(editingBar.bar)!} songId={selectedId} kit={score.meta.drum_kit || "black_pearl"}
      beatsPerBar={score.meta.beats_per_bar ?? 4}
      dirtyCount={dirtyCount}
      saving={savingBars || switchingKit}
      isMobile={isMobileUI}
      onChange={handleDraftChange}
      onNavigate={handleEditorNavigate}
      onClose={() => setEditingBarNum(null)}
      onLoopThisBar={(b) => handleLoopBar(b, true)}
      onSaveAll={handleSaveAll}
    />
  );

  if (libraryError && !score) {
    return (
      <main className="min-h-[100dvh] flex flex-col items-center justify-center gap-4 p-6 bg-[#0b1120] text-slate-100">
        <h1 className="text-lg font-bold">暫時無法讀取曲庫</h1>
        <p role="alert" className="max-w-md text-center">{libraryError}</p>
        <button type="button" className="tool min-h-11" onClick={() => window.location.reload()}>
          重新連線
        </button>

      </main>
    );
  }

  return (
    <Downloads songs={songs} playlists={playlists} activeId={selectedId} version={score && scoreVersion(score)} dirty={!!dirtyCount || savingBars || switchingKit || refreshNeeded}>
    <div className="h-[100dvh] w-screen overflow-hidden flex bg-[#0b1120] text-slate-100">
      <SongLibrary
        songs={songs}
        playlists={playlists}
        activePlaylistId={activePlaylistId}
        selectedId={selectedId}
        showIngest={showIngest}
        isMobile={isMobileUI}
        open={libraryOpen}
        demoMode={DEMO_MODE}
        onClose={() => setLibraryOpen(false)}
        onSelect={(id) => void handleSelectSong(id)}
        onSelectPlaylist={setActivePlaylistId}
        onCreatePlaylist={handleCreatePlaylist}
        onRenamePlaylist={handleRenamePlaylist}
        onDeletePlaylist={handleDeletePlaylist}
        onUpdatePlaylistSongs={handleUpdatePlaylistSongs}
        onReorderSongs={handleReorderSongs}
        onNewSong={() => {
          if (!DEMO_MODE) openIngest();
        }}
        onDelete={(id, title) => void handleDeleteSong(id, title)}
      />

      <main className="flex-1 min-w-0 h-full flex flex-col relative">
        {offline && <div role="status" className="bg-emerald-950 px-3 py-1 text-center text-xs text-emerald-200">
          離線模式 · {songs.length?"僅顯示已下載曲目":"此瀏覽器尚無下載"}{dirtyCount?" · 草稿已保留，連線後可儲存":""}
        </div>}
        {isMobileUI && (
          <div className="shrink-0 z-30 bg-[#0d1526]/95 backdrop-blur-md border-b border-slate-800 px-3 pt-[max(0.5rem,env(safe-area-inset-top))] pb-2 flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setLibraryOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-xl bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-100 shrink-0 cursor-pointer"
            >
              <Menu className="w-4 h-4 text-sky-400" />
              <span>曲庫</span>
            </button>
            <div className="min-w-0 flex-1 text-center px-1">
              <div className="text-xs font-bold text-white truncate">{showIngest || !score ? "DrumForge AI" : score.meta.title}</div>
              {!showIngest && score && (
                <div className="text-[10px] font-mono text-sky-300">
                  中位 ♩ = {Math.round(score.meta.primary_bpm * bpmMultiplier)} · {score.meta.total_bars} bars
                </div>
              )}
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => setLayoutPref("desktop")}
                title="切換為桌面版介面"
                className="p-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300 cursor-pointer"
              >
                <Monitor className="w-4 h-4" />
              </button>
              {!DEMO_MODE && (
                <button
                  type="button"
                  disabled={offline} title={offline?"新增歌曲需要連線":undefined}
                  onClick={() => showIngest ? setShowIngest(false) : openIngest()}
                  className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-xl text-xs font-bold cursor-pointer ${
                    showIngest ? "bg-slate-700 text-slate-100" : "bg-sky-500 text-slate-950 shadow shadow-sky-500/20"
                  }`}
                >
                  <Plus className="w-3.5 h-3.5" />
                  <span>{showIngest ? "返回" : "新增"}</span>
                </button>
              )}
            </div>
          </div>
        )}

        {!isMobileUI && (isMobileViewport || layoutPref === "desktop") && (
          <div className="fixed top-3 right-3 z-40">
            <button
              type="button"
              onClick={() => setLayoutPref(isMobileViewport ? "auto" : "mobile")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-slate-900/90 border border-slate-700 text-[11px] font-semibold text-sky-300 shadow-lg cursor-pointer"
            >
              <Smartphone className="w-3.5 h-3.5" />
              切換手機版
            </button>
          </div>
        )}

        {offline && !selectedId && <p className="p-6 text-slate-300">連線後在曲庫選擇「離線下載」。下載完成後，這個頁面就能離線使用。</p>}
        <div data-viewport className="flex-1 min-h-0 overflow-y-auto overflow-x-hidden">
          {!offline && !DEMO_MODE && <div hidden={!showIngest && !!selectedId} >
            <IngestPanel
              onSongDone={(job) => {
                notify(`《${job.title}》鼓譜分析完成！`);
                void fetchSongs().then(setSongs).catch(() => undefined);
              }}
              onOpenSong={(projectId) => {
                void refreshLibrary(projectId);
              }}
            />
          </div>}
          {!DEMO_MODE && (showIngest || !selectedId) ? null : !showWorkbench || !score ? (
            <div className="h-full flex items-center justify-center text-sm text-slate-400 gap-2">
              <Disc3 className="w-5 h-5 animate-spin text-sky-400" />
              正在載入鼓譜與多軌音訊...
            </div>
          ) : (
            <div className={(practiceOnly?"practice-only ":"")+(isMobileUI ? "w-full px-3 pt-3 pb-6 space-y-3" : "max-w-7xl mx-auto px-5 py-4 space-y-3")}>
              <div className="flex items-center gap-2 flex-wrap">
                <button className="tool" aria-pressed={practiceOnly} onClick={()=>setPracticeOnly(v=>!v)}>{practiceOnly?"顯示工具":"專注練習"}</button>
                <button className="tool" title={offline?"編排演出清單需要連線":undefined} disabled={offline || savingBars || switchingKit} onClick={()=>setStage(true)}>演出清單</button>
                {!DEMO_MODE && <>
                  {!dirtyCount && !refreshNeeded && <DownloadButton song={songs.find(s=>s.id===selectedId)}/>}
                  <DownloadButton/>

                </>}
                {!DEMO_MODE && edition && availableEditions(score).length>1 && (
                  <label className="flex items-center gap-2 text-sm">
                    {changingEdition ? "切換中…" : "鼓譜版本"}
                    <select className="min-h-11 rounded-xl bg-slate-800 border border-slate-600 px-3 disabled:opacity-50"
                      aria-label="鼓譜版本" title="切換時會停止播放，各版本分別儲存"
                      value={edition}
                      disabled={savingBars || switchingKit || loadingSong || changingEdition || refreshNeeded ||
                        editingBarNum !== null || dirtyCount > 0 || stage}
                      onChange={e => void toggleEdition(e.target.value as Edition)}>
                      {availableEditions(score).map(id=><option key={id} value={id}>{editionNames[id]}</option>)}
                    </select>
                  </label>
                )}
                {stage && <StagePanel available={songs} current={selectedId} dirty={dirtyCount>0} close={()=>setStage(false)}/>}
                {practiceOnly && <span className="text-xs">{score.meta.title}</span>}
              </div>
              <div className="practice-extras space-y-3">
              <header className="flex flex-wrap items-center justify-between gap-2">
                <div className="min-w-0 flex flex-wrap items-center gap-2">
                  {!isMobileUI && <h1 className="text-lg font-bold text-white truncate max-w-full">{score.meta.title}</h1>}
                  <button
                    type="button"
                    onClick={() => setBpmMultiplier((m) => (m === 1 ? 2 : 1))}
                    className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 font-mono text-xs font-bold cursor-pointer hover:bg-sky-500/25"
                    title={`自然速度 ${Math.round(score.meta.bpm_range[0] * bpmMultiplier)}–${Math.round(score.meta.bpm_range[1] * bpmMultiplier)} BPM · 點擊切換 ${bpmMultiplier === 1 ? "2x" : "1x"} 顯示`}
                  >
                    中位 ♩ = {Math.round(score.meta.primary_bpm * bpmMultiplier)}
                    {bpmMultiplier === 2 ? " (2x)" : ""}
                  </button>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono text-xs">
                    {score.meta.time_signature} · {score.meta.total_bars} 小節
                  </span>
                  {DEMO_MODE && (
                    <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-400/40 text-xs font-bold">
                      DEMO 展示版
                    </span>
                  )}
                  {queueIndex >= 0 && activeQueueIds.length > 1 && (
                    <div className="inline-flex items-center gap-1 rounded-full bg-slate-800/90 border border-slate-700 px-1.5 py-0.5 text-[11px]">
                      {activePlaylist && (
                        <span className="inline-flex items-center gap-1 text-amber-300 font-semibold pr-1 border-r border-slate-700">
                          <ListMusic className="w-3 h-3" />
                          <span className="max-w-[90px] truncate">{activePlaylist.name}</span>
                        </span>
                      )}
                      <button
                        type="button"
                        disabled={queueIndex === 0}
                        onClick={() => void handleSelectSong(activeQueueIds[queueIndex - 1])}
                        className="px-0.5 text-slate-200 hover:text-sky-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                        title="上一首"
                      >
                        <ChevronLeft className="w-3.5 h-3.5" />
                      </button>
                      <span className="font-mono text-slate-400">
                        {queueIndex + 1}/{activeQueueIds.length}
                      </span>
                      <button
                        type="button"
                        disabled={queueIndex === activeQueueIds.length - 1}
                        onClick={() => void handleSelectSong(activeQueueIds[queueIndex + 1])}
                        className="px-0.5 text-slate-200 hover:text-sky-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                        title="下一首"
                      >
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  {dirtyCount > 0 && (
                    <button
                      type="button"
                      disabled={offline || savingBars || switchingKit}
                      onClick={() => void handleSaveAll()}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-violet-500 hover:bg-violet-400 disabled:opacity-50 text-white text-xs font-bold cursor-pointer"
                    >
                      {savingBars ? <Disc3 className="w-4 h-4 animate-spin" /> : <Save className="w-4 h-4" />}
                      儲存 {dirtyCount} 個修改
                    </button>
                  )}
                  {offline ? <><button className="tool" disabled title="需要連線">鼓軌</button>
                    <button className="tool" disabled title="需要連線">PDF</button>
                    <button className="tool" disabled title="需要連線">匯出</button></> : !DEMO_MODE ? (
                    <>
                      <DrumTrackControl
                        attachedLabel={score.meta.models_used.drum_source}
                        job={drumJob && drumJob.project_id === selectedId ? drumJob : null}
                        compact={isMobileUI}
                        onUpload={(file) => void handleUploadDrumTrack(file)}
                        onRemove={() => void handleRemoveDrumTrack()}
                      />
                      {refreshNeeded ? (
                        <button type="button" disabled={savingBars} className="text-amber-300 text-xs"
                          onClick={() => void persistScore(() => retryExport(selectedId, score), false)}>
                          重試匯出與重繪
                        </button>
                      ) : <ExportMenu
                        lead={score.bars[0]?.start_sec ?? 0}
                        songId={selectedId}
                        compact={isMobileUI}
                        stemsJob={stemsJob && stemsJob.project_id === selectedId ? stemsJob : null}
                        onOpenStems={() => setStemsDialogOpen(true)}
                      />}
                    </>
                  ) : (
                    <button
                      type="button"
                      onClick={() => { if(window.confirm("Demo 列印使用初始譜面，不含格子修改。繼續？")) window.print() }}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold shadow-lg shadow-sky-500/20 transition cursor-pointer"
                    >
                      <Printer className="w-4 h-4" />
                      {isMobileUI ? "列印" : "列印 / 存 PDF"}
                    </button>
                  )}
                </div>
              </header>

              {waveformMissing && (
                <p role="status" className="text-xs text-amber-300">波形暫時無法載入，時間軸僅顯示段落。</p>
              )}
              <StructureTimeline
                score={score}
                waveform={waveform}
                loopRange={loopRange}
                bpmMultiplier={bpmMultiplier}
                isMobile={isMobileUI}
                review={{
                  position: reviewPos,
                  total: reviewBars.length,
                  bars: reviewBars,
                  onPrev: () => stepReview(-1),
                  onNext: () => stepReview(1),
                }}
                onSeek={sec=>{
                  const i=findBarIndexAt(score.bars,sec);
                  setFocusedBar(score.bars[i]?.bar ?? null);
                  seekTo(sec);
                }}
              />

              {!offline && inspecting && needsCheck(inspecting) && <div className="flex flex-wrap items-center gap-2 rounded-xl border border-amber-800 bg-amber-950/30 px-3 py-2 text-xs text-amber-100">
                <strong>第 {inspecting.bar} 節</strong>
                {inspecting.review_reason || "非休止空節，請確認是否停拍"}
                {decision(selectedId, inspecting) ? <>
                  <span>本機已{decision(selectedId,inspecting)}</span><button className="tool" onClick={()=>decide(inspecting,"")}>重新覆核</button>
                </> : <>
                  <button className="tool" onClick={()=>openEditor(inspecting.bar)}>原鼓對照與修譜</button>
                  {["採納","忽略"].map(v=><button className="tool" key={v} disabled={!!drafts[inspecting.bar]} onClick={()=>decide(inspecting,v)}>{v}</button>)}
                  <button className="tool" onClick={()=>stepReview(1)}>下一處</button>
                </>}
              </div>}
              </div>
              {DEMO_MODE && <p className="text-amber-300 text-xs">Demo 修改可在編輯格與合成預聽確認，向量譜和列印仍為初始版本。</p>}
              <DrumScoreView
                score={score}
                systemsPayload={systemsPayload}
                layout={scoreLayout}
                onLayoutChange={(l) => void changeScoreLayout(l)}
                loopRange={loopRange}
                focusedBar={focusedBar}
                dirtyBars={dirtyBars}
                isMobile={isMobileUI}
                scrollRequest={scrollRequest}
                onSelectBar={handleSelectBar}
                onSeek={(sec,play)=>{
                  if(loopRange && (sec<loopRange.startSec || sec>=loopRange.endSec)) clearLoop();
                  seekTo(sec);
                  if(play) setPlayRequestSeq(n=>n+1);
                }}
                onLoopBar={handleLoopBar}
                onEditBar={openEditor}
              />

              {!isMobileUI && (
                <p className="text-[11px] text-slate-500 pb-2">
                  空白鍵 播放／暫停 · ← 減速 · → 加速 · Shift + ←／→ 上一／下一小節 · A／B 設定循環 · J／K 待覆核 · L 循環小節{!offline && " · E 編輯"} · Shift + 點擊延伸循環 · Esc 關閉
                </p>
              )}
            </div>
          )}
        </div>

        {showWorkbench && !isMobileUI && editorPanel && (
          <div className="shrink-0 h-[44vh] min-h-[280px] border-t border-slate-700 shadow-[0_-10px_30px_rgba(0,0,0,0.45)]">
            {editorPanel}
          </div>
        )}

        {showWorkbench && score && selectedId && !changingEdition && !exportFailed(score) && (
          <MultiTrackPlayer
            key={selectedId + ":" + session.current + ":" + edition}
            songId={selectedId}
            score={score}
            synthRev={synthRev}
            drumKits={offline?[]:drumKits}
            activeDrumKit={score.meta.drum_kit || "black_pearl"}
            switchingKit={switchingKit || savingBars || refreshNeeded}
            onSwitchDrumKit={(kitId) => void handleSwitchDrumKit(kitId)}
            loopRange={loopRange}
            loopPendingStart={loopPendingStart}
            playbackRate={playbackRate}
            bpmMultiplier={bpmMultiplier}
            isMobile={isMobileUI}
            onPlaybackRateChange={setPlaybackRate}
            onSetLoopPoint={handleSetLoopPoint}
            onClearLoop={clearLoop}
            seekRequest={seekRequest}
            playRequestSeq={playRequestSeq}
            instrumentsReady={instrumentsReady}
            instrumentsProgress={instrumentsJob && instrumentsJob.project_id === selectedId ? instrumentsJob.progress : null}
            onSeparateInstruments={() => void handleSeparateInstruments()}
          />
        )}
      </main>

      {showWorkbench && isMobileUI && editorPanel}

      {showWorkbench && stemsDialogOpen && selectedId && (
        <StemFilesDialog
          songId={selectedId}
          refreshKey={stemsListRev}
          instrumentsProgress={instrumentsJob && instrumentsJob.project_id === selectedId ? instrumentsJob.progress : null}
          stemsJob={stemsJob && stemsJob.project_id === selectedId ? stemsJob : null}
          onSeparateInstruments={() => void handleSeparateInstruments()}
          onStemsPack={origin => void handleStemsPack(origin)}
          onClose={() => setStemsDialogOpen(false)}
        />
      )}

      {toast && (
        <div
          className={`fixed z-50 flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 border text-xs font-semibold shadow-2xl ${
            toast.kind === "err" ? "border-rose-500/60 text-rose-200" : "border-emerald-500/50 text-emerald-200"
          } ${isMobileUI ? "bottom-24 inset-x-3 justify-center" : "bottom-20 right-5"}`}
          role={toast.kind === "err" ? "alert" : "status"}
        >
          {toast.kind === "err" ? (
            <XCircle className="w-4 h-4 text-rose-400 shrink-0" />
          ) : (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          )}
          <span>{toast.msg}</span>
        </div>
      )}
    </div>
    </Downloads>
  );
}

export default App;
