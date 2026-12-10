import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Disc3,
  ExternalLink,
  FileDown,
  Headphones,
  ListMusic,
  Menu,
  Monitor,
  Music,
  Plus,
  Smartphone,
} from "lucide-react";
import {
  createPlaylist,
  deletePlaylist,
  deleteSong,
  exportUrl,
  fetchDrumKits,
  fetchLibrary,
  fetchRenderSystems,
  fetchScore,
  fetchSongs,
  fetchWaveform,
  saveScore,
  saveSongOrder,
  switchSongDrumKit,
  updatePlaylist,
} from "./api/client";
import { BarEditorDrawer } from "./components/BarEditorDrawer";
import { DrumScoreView } from "./components/DrumScoreView";
import { IngestPanel } from "./components/IngestPanel";
import { MultiTrackPlayer } from "./components/MultiTrackPlayer";
import { SongLibrary } from "./components/SongLibrary";
import { StructureTimeline } from "./components/StructureTimeline";
import { useDeviceMode } from "./hooks/useIsMobile";
import type {
  BarData,
  DrumKitOption,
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

export function App() {
  const { isMobileViewport, isMobileUI, layoutPref, setLayoutPref } = useDeviceMode();
  const [libraryOpen, setLibraryOpen] = useState(false);

  const [songs, setSongs] = useState<SongSummary[]>([]);
  const [playlists, setPlaylists] = useState<PlaylistItem[]>([]);
  const [activePlaylistId, setActivePlaylistId] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showIngest, setShowIngest] = useState(false);

  const [score, setScore] = useState<ScoreDocument | null>(null);
  const [systemsPayload, setSystemsPayload] = useState<RenderSystemsPayload | null>(null);
  const [waveform, setWaveform] = useState<WaveformData | null>(null);
  const [loadingSong, setLoadingSong] = useState(false);

  const [currentTime, setCurrentTime] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [bpmMultiplier, setBpmMultiplier] = useState<1 | 2>(1);
  const [loopRange, setLoopRange] = useState<LoopRange | null>(null);
  const [seekRequest, setSeekRequest] = useState<{ sec: number; seq: number } | null>(null);
  const [playRequestSeq, setPlayRequestSeq] = useState(0);

  const [editingBarNum, setEditingBarNum] = useState<number | null>(null);
  const [savingBar, setSavingBar] = useState(false);
  const [synthRev, setSynthRev] = useState(0);
  const [drumKits, setDrumKits] = useState<DrumKitOption[]>(FALLBACK_DRUM_KITS);
  const [switchingKit, setSwitchingKit] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const loadSongDetails = useCallback(async (songId: string) => {
    setLoadingSong(true);
    setLoopRange(null);
    setCurrentTime(0);
    setEditingBarNum(null);
    try {
      const [sc, sys, wf] = await Promise.all([
        fetchScore(songId),
        fetchRenderSystems(songId),
        fetchWaveform(songId),
      ]);
      setScore(sc);
      setSystemsPayload(sys);
      setWaveform(wf);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "載入歌曲資料失敗");
    } finally {
      setLoadingSong(false);
    }
  }, []);

  const refreshLibrary = useCallback(
    async (preferId?: string) => {
      const [list, lib] = await Promise.all([
        fetchSongs(),
        fetchLibrary().catch(() => ({ song_order: [], playlists: [] })),
      ]);
      setSongs(list);
      setPlaylists(lib.playlists);
      const target = preferId ?? selectedId ?? list[0]?.id ?? null;
      if (target && list.some((s) => s.id === target)) {
        setSelectedId(target);
        setShowIngest(false);
        await loadSongDetails(target);
      } else if (list.length === 0) {
        setSelectedId(null);
        setShowIngest(true);
      }
    },
    [selectedId, loadSongDetails]
  );

  useEffect(() => {
    void refreshLibrary();
    void fetchDrumKits()
      .then((kits) => {
        if (kits.length > 0) setDrumKits(kits);
      })
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 4000);
    return () => window.clearTimeout(t);
  }, [toast]);

  async function handleSelectSong(id: string) {
    setShowIngest(false);
    setSelectedId(id);
    await loadSongDetails(id);
  }

  async function handleDeleteSong(id: string, title: string) {
    if (!window.confirm(`確定要刪除《${title}》的所有分析檔與鼓譜嗎？`)) return;
    await deleteSong(id);
    const nextList = await fetchSongs();
    setSongs(nextList);
    setPlaylists((prev) =>
      prev.map((pl) => ({ ...pl, song_ids: pl.song_ids.filter((sid) => sid !== id) }))
    );
    if (selectedId === id) {
      const nextId = nextList[0]?.id ?? null;
      setSelectedId(nextId);
      if (nextId) {
        await loadSongDetails(nextId);
      } else {
        setScore(null);
        setSystemsPayload(null);
        setWaveform(null);
        setShowIngest(true);
      }
    }
    setToast(`已刪除《${title}》`);
  }

  async function handleCreatePlaylist(name: string, initialSongIds: string[] = []) {
    try {
      const created = await createPlaylist(name, initialSongIds);
      setPlaylists((prev) => [...prev, created]);
      setActivePlaylistId(created.id);
      setToast(`已建立播放清單「${created.name}」`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "建立播放清單失敗");
    }
  }

  async function handleRenamePlaylist(playlistId: string, name: string) {
    const prevPlaylists = playlists;
    setPlaylists((prev) => prev.map((pl) => (pl.id === playlistId ? { ...pl, name } : pl)));
    try {
      const updated = await updatePlaylist(playlistId, { name });
      setPlaylists((prev) => prev.map((pl) => (pl.id === playlistId ? updated : pl)));
      setToast(`已更名為「${updated.name}」`);
    } catch (err) {
      setPlaylists(prevPlaylists);
      setToast(err instanceof Error ? err.message : "重新命名失敗");
    }
  }

  async function handleDeletePlaylist(playlistId: string, name: string) {
    if (!window.confirm(`確定要刪除播放清單「${name}」嗎？（不會刪除任何歌曲檔案）`)) return;
    try {
      await deletePlaylist(playlistId);
      setPlaylists((prev) => prev.filter((pl) => pl.id !== playlistId));
      if (activePlaylistId === playlistId) setActivePlaylistId(null);
      setToast(`已刪除播放清單「${name}」`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "刪除播放清單失敗");
    }
  }

  async function handleUpdatePlaylistSongs(playlistId: string, songIds: string[]) {
    const prevPlaylists = playlists;
    setPlaylists((prev) =>
      prev.map((pl) => (pl.id === playlistId ? { ...pl, song_ids: songIds } : pl))
    );
    try {
      const updated = await updatePlaylist(playlistId, { song_ids: songIds });
      setPlaylists((prev) => prev.map((pl) => (pl.id === playlistId ? updated : pl)));
    } catch (err) {
      setPlaylists(prevPlaylists);
      setToast(err instanceof Error ? err.message : "更新播放清單失敗");
    }
  }

  async function handleReorderSongs(orderedSongIds: string[]) {
    if (activePlaylistId !== null) {
      await handleUpdatePlaylistSongs(activePlaylistId, orderedSongIds);
      return;
    }
    const prevSongs = songs;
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
      await saveSongOrder(orderedSongIds);
    } catch (err) {
      setSongs(prevSongs);
      setToast(err instanceof Error ? err.message : "儲存曲目順序失敗");
    }
  }

  function handleSeek(sec: number) {
    setSeekRequest((prev) => ({ sec, seq: (prev?.seq ?? 0) + 1 }));
    setCurrentTime(sec);
  }

  function handleLoopBar(bar: BarData) {
    setLoopRange({
      startBar: bar.bar,
      endBar: bar.bar,
      startSec: bar.start_sec,
      endSec: bar.end_sec,
    });
    setPlaybackRate(0.6);
    setSeekRequest((prev) => ({ sec: bar.start_sec, seq: (prev?.seq ?? 0) + 1 }));
    setPlayRequestSeq((s) => s + 1);
  }

  async function handleSaveBar(updatedBar: BarData) {
    if (!score || !selectedId) return;
    setSavingBar(true);
    try {
      const nextBars = score.bars.map((b) => (b.bar === updatedBar.bar ? updatedBar : b));
      const nextScore: ScoreDocument = { ...score, bars: nextBars };
      const saved = await saveScore(selectedId, nextScore, true);
      const nextSys = await fetchRenderSystems(selectedId);
      setScore(saved);
      setSystemsPayload(nextSys);
      setSynthRev((r) => r + 1);
      setEditingBarNum(null);
      setToast(`第 ${updatedBar.bar} 小節已儲存，試聽音軌與 PDF/MIDI 已同步更新！`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "儲存失敗");
    } finally {
      setSavingBar(false);
    }
  }

  async function handleSwitchDrumKit(kitId: string) {
    if (!selectedId || switchingKit) return;
    if ((score?.meta.drum_kit || "black_pearl") === kitId) return;
    setSwitchingKit(true);
    try {
      const updated = await switchSongDrumKit(selectedId, kitId);
      setScore(updated);
      setSynthRev((r) => r + 1);
      const kitName = drumKits.find((k) => k.id === kitId)?.name ?? kitId;
      setToast(`已切換為「${kitName}」真實鼓組音色！`);
    } catch (err) {
      setToast(err instanceof Error ? err.message : "切換鼓組音色失敗");
    } finally {
      setSwitchingKit(false);
    }
  }

  const editingBar = score?.bars.find((b) => b.bar === editingBarNum) ?? null;
  const activePlaylist = playlists.find((p) => p.id === activePlaylistId) ?? null;
  const songIdsSet = new Set(songs.map((s) => s.id));
  const activeQueueIds = activePlaylist
    ? activePlaylist.song_ids.filter((id) => songIdsSet.has(id))
    : songs.map((s) => s.id);
  const queueIndex = selectedId ? activeQueueIds.indexOf(selectedId) : -1;

  return (
    <div className="h-[100dvh] w-screen overflow-hidden flex bg-[#0b1120] text-slate-100">
      <SongLibrary
        songs={songs}
        playlists={playlists}
        activePlaylistId={activePlaylistId}
        selectedId={selectedId}
        showIngest={showIngest}
        isMobile={isMobileUI}
        open={libraryOpen}
        onClose={() => setLibraryOpen(false)}
        onSelect={(id) => void handleSelectSong(id)}
        onSelectPlaylist={setActivePlaylistId}
        onCreatePlaylist={handleCreatePlaylist}
        onRenamePlaylist={handleRenamePlaylist}
        onDeletePlaylist={handleDeletePlaylist}
        onUpdatePlaylistSongs={handleUpdatePlaylistSongs}
        onReorderSongs={handleReorderSongs}
        onNewSong={() => setShowIngest(true)}
        onDelete={(id, title) => void handleDeleteSong(id, title)}
      />

      <main className="flex-1 min-w-0 h-full overflow-y-auto overflow-x-hidden relative">
        {isMobileUI && (
          <div className="sticky top-0 z-30 bg-[#0d1526]/95 backdrop-blur-md border-b border-slate-800 px-3 pt-[max(0.5rem,env(safe-area-inset-top))] pb-2 flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setLibraryOpen(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-2 rounded-xl bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-100 shrink-0 cursor-pointer"
            >
              <Menu className="w-4 h-4 text-sky-400" />
              <span>曲庫</span>
            </button>

            <div className="min-w-0 flex-1 text-center px-1">
              <div className="text-xs font-bold text-white truncate">
                {showIngest || !score ? "DrumForge AI" : score.meta.title}
              </div>
              {!showIngest && score && (
                <div className="text-[10px] font-mono text-sky-300">
                  ♩ = {(score.meta.primary_bpm * bpmMultiplier).toFixed(1)} BPM · {score.meta.total_bars} bars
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
              <button
                type="button"
                onClick={() => setShowIngest((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-xl text-xs font-bold cursor-pointer ${
                  showIngest
                    ? "bg-slate-700 text-slate-100"
                    : "bg-sky-500 text-slate-950 shadow shadow-sky-500/20"
                }`}
              >
                <Plus className="w-3.5 h-3.5" />
                <span>{showIngest ? "返回" : "新增"}</span>
              </button>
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

        {showIngest || !selectedId ? (
          <IngestPanel
            onJobCompleted={(projectId) => {
              setToast("新歌曲鼓譜分析完成！");
              void refreshLibrary(projectId);
            }}
          />
        ) : loadingSong || !score ? (
          <div className="h-full flex items-center justify-center text-sm text-slate-400 gap-2">
            <Disc3 className="w-5 h-5 animate-spin text-sky-400" />
            正在載入鼓譜與多軌音訊...
          </div>
        ) : (
          <div
            className={
              isMobileUI
                ? "w-full px-3 pt-3 pb-28 space-y-3"
                : "max-w-7xl mx-auto p-5 space-y-4"
            }
          >
            {/* Song Workbench Header */}
            <header className="bg-slate-900/80 border border-slate-800 rounded-2xl p-3.5 sm:p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3 sm:gap-4">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h1 className="text-lg sm:text-xl font-bold text-white truncate max-w-full">
                    {score.meta.title}
                  </h1>
                  <span className="px-2 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 font-mono text-xs font-bold">
                    ♩ = {(score.meta.primary_bpm * bpmMultiplier).toFixed(1)} BPM
                  </span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono text-xs">
                    {score.meta.time_signature} · {score.meta.total_bars} 小節 ({score.meta.active_drum_bars} 演奏)
                  </span>
                </div>
                <div className="text-xs text-slate-400 mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span>自然速度曲線：{(score.meta.bpm_range[0] * bpmMultiplier).toFixed(1)} – {(score.meta.bpm_range[1] * bpmMultiplier).toFixed(1)} BPM</span>
                  <span className="hidden sm:inline">•</span>
                  <button
                    type="button"
                    onClick={() => setBpmMultiplier((m) => (m === 1 ? 2 : 1))}
                    className="text-sky-400 hover:text-sky-300 underline underline-offset-2 cursor-pointer"
                  >
                    切換為 {bpmMultiplier === 1 ? `2x (${score.meta.double_time_bpm.toFixed(1)})` : `1x (${score.meta.primary_bpm.toFixed(1)})`} 顯示
                  </button>
                  {queueIndex >= 0 && activeQueueIds.length > 1 && (
                    <>
                      <span className="hidden sm:inline">•</span>
                      <div className="inline-flex items-center gap-1 rounded-full bg-slate-800/90 border border-slate-700 px-2 py-0.5 text-[11px]">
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
                          className="inline-flex items-center gap-0.5 px-1 text-slate-200 hover:text-sky-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                          title="上一首"
                        >
                          <ChevronLeft className="w-3.5 h-3.5" />
                          <span>上一首</span>
                        </button>
                        <span className="font-mono text-slate-400 px-1">
                          {queueIndex + 1}/{activeQueueIds.length}
                        </span>
                        <button
                          type="button"
                          disabled={queueIndex === activeQueueIds.length - 1}
                          onClick={() => void handleSelectSong(activeQueueIds[queueIndex + 1])}
                          className="inline-flex items-center gap-0.5 px-1 text-slate-200 hover:text-sky-300 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                          title="下一首"
                        >
                          <span>下一首</span>
                          <ChevronRight className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              </div>

              {/* Export & Download Buttons */}
              <div className="grid grid-cols-2 sm:flex sm:flex-wrap items-center gap-2">
                <a
                  href={exportUrl(selectedId, "pdf", false)}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 transition"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  預覽 PDF
                </a>
                <a
                  href={exportUrl(selectedId, "pdf", true)}
                  className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold shadow-lg shadow-sky-500/20 transition"
                >
                  <FileDown className="w-4 h-4" />
                  下載 PDF 鼓譜
                </a>
                <a
                  href={exportUrl(selectedId, "midi", true)}
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 transition"
                >
                  <Music className="w-3.5 h-3.5 text-amber-300" />
                  MIDI
                </a>
                <a
                  href={exportUrl(selectedId, "compare_mp3", true)}
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold text-slate-200 transition"
                >
                  <Headphones className="w-3.5 h-3.5 text-emerald-300" />
                  對照 MP3
                </a>
              </div>
            </header>

            <StructureTimeline
              score={score}
              waveform={waveform}
              currentTime={currentTime}
              loopRange={loopRange}
              bpmMultiplier={bpmMultiplier}
              isMobile={isMobileUI}
              onSeek={handleSeek}
              onLoopBar={handleLoopBar}
            />

            <MultiTrackPlayer
              songId={selectedId}
              score={score}
              synthRev={synthRev}
              drumKits={drumKits}
              activeDrumKit={score.meta.drum_kit || "black_pearl"}
              switchingKit={switchingKit}
              onSwitchDrumKit={(kitId) => void handleSwitchDrumKit(kitId)}
              loopRange={loopRange}
              playbackRate={playbackRate}
              isMobile={isMobileUI}
              onPlaybackRateChange={setPlaybackRate}
              onTimeUpdate={setCurrentTime}
              onClearLoop={() => setLoopRange(null)}
              seekRequest={seekRequest}
              playRequestSeq={playRequestSeq}
            />

            <DrumScoreView
              score={score}
              systemsPayload={systemsPayload}
              currentTime={currentTime}
              loopRange={loopRange}
              selectedBar={editingBarNum}
              isMobile={isMobileUI}
              onSeek={handleSeek}
              onLoopBar={handleLoopBar}
              onEditBar={(bn) => setEditingBarNum(bn)}
            />
          </div>
        )}
      </main>

      <BarEditorDrawer
        bar={editingBar}
        beatsPerBar={score?.meta.beats_per_bar ?? 4}
        saving={savingBar}
        isMobile={isMobileUI}
        onClose={() => setEditingBarNum(null)}
        onLoopThisBar={handleLoopBar}
        onSaveBar={handleSaveBar}
      />

      {toast && (
        <div
          className={`fixed z-50 flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 border border-emerald-500/50 text-emerald-200 text-xs font-semibold shadow-2xl ${
            isMobileUI ? "bottom-24 inset-x-3 justify-center" : "bottom-5 right-5"
          }`}
        >
          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}

export default App;
