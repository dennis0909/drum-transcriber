import {offline} from "../offline/storage";
import {DownloadButton} from "../offline/Downloads";
import { useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  FileDown,
  FolderPlus,
  GripVertical,
  ListPlus,
  Music2,
  Pencil,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import { exportUrl } from "../api/client";
import type { PlaylistItem, SongSummary } from "../types/score";

interface SongLibraryProps {
  songs: SongSummary[];
  playlists: PlaylistItem[];
  activePlaylistId: string | null;
  selectedId: string | null;
  showIngest: boolean;
  isMobile?: boolean;
  open?: boolean;
  onClose?: () => void;
  onSelect: (id: string) => void;
  onSelectPlaylist: (playlistId: string | null) => void;
  onCreatePlaylist: (name: string, songIds?: string[]) => Promise<void>;
  onRenamePlaylist: (playlistId: string, name: string) => Promise<void>;
  onDeletePlaylist: (playlistId: string, name: string) => Promise<void>;
  onUpdatePlaylistSongs: (playlistId: string, songIds: string[]) => Promise<void>;
  onReorderSongs: (songIds: string[]) => Promise<void>;
  onNewSong: () => void;
  onDelete: (id: string, title: string) => void;
  demoMode?: boolean;
}

function fmtDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function SongLibrary({
  songs,
  playlists,
  activePlaylistId,
  selectedId,
  showIngest,
  isMobile = false,
  open = false,
  onClose,
  onSelect,
  onSelectPlaylist,
  onCreatePlaylist,
  onRenamePlaylist,
  onDeletePlaylist,
  onUpdatePlaylistSongs,
  onReorderSongs,
  onNewSong,
  onDelete,
  demoMode = false,
}: SongLibraryProps) {
  const [creatingPlaylist, setCreatingPlaylist] = useState(false);
  const [newPlaylistName, setNewPlaylistName] = useState("");
  const [pendingSeedSongId, setPendingSeedSongId] = useState<string | null>(null);

  const [renamingPlaylist, setRenamingPlaylist] = useState(false);
  const [renameValue, setRenameValue] = useState("");

  const [reorderMode, setReorderMode] = useState(false);
  const [pickingSongs, setPickingSongs] = useState(false);
  const [assigningSongId, setAssigningSongId] = useState<string | null>(null);

  const [dragSongId, setDragSongId] = useState<string | null>(null);
  const [dragOverSongId, setDragOverSongId] = useState<string | null>(null);

  useEffect(() => {
    setRenamingPlaylist(false);
    setPickingSongs(false);
    setAssigningSongId(null);
  }, [activePlaylistId]);

  useEffect(()=>{
    if(offline){
      setCreatingPlaylist(false);
      setPickingSongs(false);
      setReorderMode(false);
      setRenamingPlaylist(false);
      setAssigningSongId(null);
    }
  },[offline]);

  if (isMobile && !open) return null;

  const songById = new Map(songs.map((s) => [s.id, s]));
  const activePlaylist = playlists.find((p) => p.id === activePlaylistId) ?? null;
  const displayedSongs: SongSummary[] = activePlaylist
    ? activePlaylist.song_ids
        .map((id) => songById.get(id))
        .filter((s): s is SongSummary => Boolean(s))
    : songs;

  async function submitCreatePlaylist() {
    const trimmed = newPlaylistName.trim();
    if (!trimmed) return;
    const seedIds = pendingSeedSongId ? [pendingSeedSongId] : [];
    setCreatingPlaylist(false);
    setNewPlaylistName("");
    setPendingSeedSongId(null);
    await onCreatePlaylist(trimmed, seedIds);
  }

  async function submitRenamePlaylist() {
    if (!activePlaylist) return;
    const trimmed = renameValue.trim();
    if (!trimmed || trimmed === activePlaylist.name) {
      setRenamingPlaylist(false);
      return;
    }
    setRenamingPlaylist(false);
    await onRenamePlaylist(activePlaylist.id, trimmed);
  }

  function moveSong(index: number, delta: -1 | 1) {
    const target = index + delta;
    if (target < 0 || target >= displayedSongs.length) return;
    const ids = displayedSongs.map((s) => s.id);
    [ids[index], ids[target]] = [ids[target], ids[index]];
    void onReorderSongs(ids);
  }

  function handleDropOn(targetId: string) {
    if (!dragSongId || dragSongId === targetId) {
      setDragSongId(null);
      setDragOverSongId(null);
      return;
    }
    const ids = displayedSongs.map((s) => s.id);
    const fromIdx = ids.indexOf(dragSongId);
    const toIdx = ids.indexOf(targetId);
    if (fromIdx === -1 || toIdx === -1) {
      setDragSongId(null);
      setDragOverSongId(null);
      return;
    }
    const [moved] = ids.splice(fromIdx, 1);
    ids.splice(toIdx, 0, moved);
    setDragSongId(null);
    setDragOverSongId(null);
    void onReorderSongs(ids);
  }

  function toggleSongInPlaylist(playlist: PlaylistItem, songId: string) {
    const exists = playlist.song_ids.includes(songId);
    const nextIds = exists
      ? playlist.song_ids.filter((id) => id !== songId)
      : [...playlist.song_ids, songId];
    void onUpdatePlaylistSongs(playlist.id, nextIds);
  }

  const content = (
    <aside
      className={
        isMobile
          ? "w-[85vw] max-w-xs h-full border-r border-slate-800 bg-[#0d1526] flex flex-col shadow-2xl pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)]"
          : "w-76 shrink-0 border-r border-slate-800 bg-[#0d1526] flex flex-col h-full"
      }
    >
      <div className="p-4 border-b border-slate-800 flex items-center justify-between gap-2.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-sky-500 to-cyan-400 flex items-center justify-center text-slate-950 font-black shadow-lg shadow-sky-500/20 shrink-0">
            <Music2 className="w-5 h-5" />
          </div>
          <div className="min-w-0">
            <div className="text-sm font-bold text-white tracking-wide truncate flex items-center gap-1.5">
              <span>DrumForge AI</span>
              {demoMode && (
                <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-400/50 text-[10px] font-bold shrink-0">
                  DEMO
                </span>
              )}
            </div>
            <div className="text-[11px] text-slate-400 truncate">爵士鼓採譜與分軌工作台</div>
          </div>
        </div>
        {isMobile && onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉曲庫"
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" />
          </button>
        )}
      </div>

      {!demoMode && <div className="flex flex-wrap items-center gap-1 px-2">
        <DownloadButton/>
        {activePlaylist && !!displayedSongs.length && <DownloadButton list={displayedSongs}/>}
      </div>}
      {!demoMode && (
        <div className="p-3 border-b border-slate-800/80">
          <button
            type="button" disabled={offline} title={offline?"需要連線":undefined}
            onClick={() => {
              onNewSong();
              onClose?.();
            }}
            className={`disabled:opacity-40 w-full flex items-center justify-center gap-2 py-2.5 px-3 rounded-lg text-sm font-semibold transition cursor-pointer ${
              showIngest
                ? "bg-sky-500 text-slate-950 shadow-md shadow-sky-500/25"
                : "bg-sky-500/15 text-sky-300 border border-sky-500/40 hover:bg-sky-500/25"
            }`}
          >
            <Plus className="w-4 h-4" />
            新增歌曲（上傳 / 貼連結）
          </button>
        </div>
      )}

      {/* Playlist / Grouping Pills */}
      <div className="px-3 pt-2.5 pb-2 border-b border-slate-800/80 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            播放清單 / 群組
          </span>
          <button
            type="button" disabled={offline} title={offline?"需要連線":undefined}
            onClick={() => {
              setPendingSeedSongId(null);
              setCreatingPlaylist((v) => !v);
              setNewPlaylistName("");
            }}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-[11px] font-semibold text-sky-300 transition cursor-pointer"
          >
            <Plus className="w-3 h-3" />
            新增清單
          </button>
        </div>

        {creatingPlaylist && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submitCreatePlaylist();
            }}
            className="flex items-center gap-1.5"
          >
            <input
              type="text"
              value={newPlaylistName}
              onChange={(e) => setNewPlaylistName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setCreatingPlaylist(false);
                  setPendingSeedSongId(null);
                }
              }}
              placeholder="例如：練團歌單、五月天"
              maxLength={40}
              autoFocus
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-md bg-slate-900 border border-sky-500/60 text-xs text-white placeholder:text-slate-500 focus:outline-none"
            />
            <button
              type="submit"
              className="px-2.5 py-1.5 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-bold cursor-pointer shrink-0"
            >
              建立
            </button>
            <button
              type="button"
              onClick={() => {
                setCreatingPlaylist(false);
                setPendingSeedSongId(null);
              }}
              className="p-1.5 rounded-md bg-slate-800 text-slate-400 hover:text-white cursor-pointer shrink-0"
              aria-label="取消新增清單"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </form>
        )}

        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => onSelectPlaylist(null)}
            className={`px-2.5 py-1 rounded-full text-[11px] font-semibold border transition cursor-pointer ${
              activePlaylistId === null
                ? "bg-sky-500 text-slate-950 border-sky-400 shadow-sm"
                : "bg-slate-900/70 text-slate-300 border-slate-700/80 hover:border-slate-500"
            }`}
          >
            全部曲庫 ({songs.length})
          </button>
          {playlists.map((pl) => {
            const isActive = activePlaylistId === pl.id;
            const validCount = pl.song_ids.filter((id) => songById.has(id)).length;
            return (
              <button
                key={pl.id}
                type="button"
                onClick={() => onSelectPlaylist(pl.id)}
                className={`max-w-[165px] truncate px-2.5 py-1 rounded-full text-[11px] font-semibold border transition cursor-pointer ${
                  isActive
                    ? "bg-amber-400 text-slate-950 border-amber-300 shadow-sm"
                    : "bg-slate-900/70 text-slate-300 border-slate-700/80 hover:border-slate-500"
                }`}
                title={`${pl.name} (${validCount})`}
              >
                {pl.name} ({validCount})
              </button>
            );
          })}
        </div>
      </div>

      {/* Active List Toolbar */}
      <div className="px-3 pt-2.5 pb-1.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0 text-[11px] font-semibold tracking-wider text-slate-400 truncate">
            {activePlaylist
              ? `${activePlaylist.name} (${displayedSongs.length})`
              : `全部曲庫 (${displayedSongs.length})`}
          </div>
          <fieldset disabled={offline} title={offline?"需要連線":undefined} className="disabled:opacity-40 flex items-center gap-1 shrink-0">
            {displayedSongs.length > 1 && (
              <button
                type="button"
                onClick={() => setReorderMode((v) => !v)}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                  reorderMode
                    ? "bg-sky-500 text-slate-950 border-sky-400"
                    : "bg-slate-800/80 text-slate-300 border-slate-700 hover:border-slate-500"
                }`}
                title="調整曲目順序"
              >
                <ArrowUpDown className="w-3 h-3" />
                {reorderMode ? "完成" : "排序"}
              </button>
            )}
            {activePlaylist && (
              <>
                <button
                  type="button"
                  onClick={() => setPickingSongs((v) => !v)}
                  className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                    pickingSongs
                      ? "bg-emerald-500 text-slate-950 border-emerald-400"
                      : "bg-slate-800/80 text-slate-300 border-slate-700 hover:border-slate-500"
                  }`}
                  title="從曲庫加入或移出歌曲"
                >
                  <ListPlus className="w-3 h-3" />
                  選曲
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setRenameValue(activePlaylist.name);
                    setRenamingPlaylist((v) => !v);
                  }}
                  className="p-1.5 rounded-md bg-slate-800/80 text-slate-300 border border-slate-700 hover:border-slate-500 transition cursor-pointer"
                  title="重新命名此播放清單"
                  aria-label="重新命名此播放清單"
                >
                  <Pencil className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  onClick={() => void onDeletePlaylist(activePlaylist.id, activePlaylist.name)}
                  className="p-1.5 rounded-md bg-slate-800/80 text-slate-400 hover:text-rose-400 border border-slate-700 hover:border-rose-500/50 transition cursor-pointer"
                  title="刪除此播放清單（不刪除歌曲）"
                  aria-label="刪除此播放清單"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </>
            )}
          </fieldset>
        </div>

        {renamingPlaylist && activePlaylist && (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submitRenamePlaylist();
            }}
            className="flex items-center gap-1.5"
          >
            <input
              type="text"
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") setRenamingPlaylist(false);
              }}
              maxLength={40}
              autoFocus
              className="flex-1 min-w-0 px-2.5 py-1.5 rounded-md bg-slate-900 border border-amber-400/60 text-xs text-white focus:outline-none"
            />
            <button
              type="submit"
              className="px-2.5 py-1.5 rounded-md bg-amber-400 hover:bg-amber-300 text-slate-950 text-xs font-bold cursor-pointer shrink-0"
            >
              儲存
            </button>
            <button
              type="button"
              onClick={() => setRenamingPlaylist(false)}
              className="p-1.5 rounded-md bg-slate-800 text-slate-400 hover:text-white cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </form>
        )}

        {pickingSongs && activePlaylist && (
          <div className="rounded-lg border border-emerald-500/40 bg-slate-900/90 p-2 space-y-1 max-h-44 overflow-y-auto">
            <div className="flex items-center justify-between text-[11px] font-semibold text-emerald-300 px-1 pb-1 border-b border-slate-800">
              <span>勾選加入「{activePlaylist.name}」</span>
              <button
                type="button"
                onClick={() => setPickingSongs(false)}
                className="text-slate-400 hover:text-white cursor-pointer"
              >
                收起
              </button>
            </div>
            {songs.map((s) => {
              const checked = activePlaylist.song_ids.includes(s.id);
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleSongInPlaylist(activePlaylist, s.id)}
                  className={`w-full flex items-center gap-2 px-2 py-1.5 rounded text-left text-xs transition cursor-pointer ${
                    checked
                      ? "bg-emerald-500/15 text-emerald-100"
                      : "text-slate-300 hover:bg-slate-800/80"
                  }`}
                >
                  <span
                    className={`w-4 h-4 rounded border flex items-center justify-center shrink-0 ${
                      checked
                        ? "bg-emerald-500 border-emerald-400 text-slate-950"
                        : "border-slate-600"
                    }`}
                  >
                    {checked && <Check className="w-3 h-3" />}
                  </span>
                  <span className="truncate flex-1">{s.title}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Song Cards */}
      <div className="flex-1 overflow-y-auto px-2.5 pb-4 space-y-1.5">
        {displayedSongs.length === 0 ? (
          <div className="text-xs text-slate-500 px-3 py-6 text-center leading-relaxed space-y-2">
            {activePlaylist ? (
              <>
                <div>此播放清單目前沒有歌曲。</div>
                <button
                  type="button"
                  onClick={() => setPickingSongs(true)}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-semibold cursor-pointer"
                >
                  <ListPlus className="w-3.5 h-3.5" />
                  從曲庫挑選歌曲
                </button>
              </>
            ) : (
              <div>
                尚未有任何歌曲。<br />
                點擊上方按鈕上傳音檔或貼上音樂連結。
              </div>
            )}
          </div>
        ) : (
          displayedSongs.map((song, idx) => {
            const active = !showIngest && selectedId === song.id;
            const isDragOver = dragOverSongId === song.id && dragSongId !== song.id;
            const assigningThis = assigningSongId === song.id;

            return (
              <div
                key={song.id}
                tabIndex={0}
                role="group"
                aria-label={song.title}
                onKeyDown={e=>{
                  if (e.currentTarget!==e.target || e.nativeEvent.isComposing) return;
                  if (e.key==="Enter" || e.key===" ") {
                    e.preventDefault(); e.stopPropagation();
                    if(!reorderMode){onSelect(song.id);onClose?.()}
                  }
                }}
                draggable={!offline && !isMobile}
                onDragStart={(e) => {
                  setDragSongId(song.id);
                  e.dataTransfer.effectAllowed = "move";
                }}
                onDragOver={(e) => {
                  if (!dragSongId || isMobile) return;
                  e.preventDefault();
                  e.dataTransfer.dropEffect = "move";
                  if (dragOverSongId !== song.id) setDragOverSongId(song.id);
                }}
                onDragLeave={() => {
                  if (dragOverSongId === song.id) setDragOverSongId(null);
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  handleDropOn(song.id);
                }}
                onDragEnd={() => {
                  setDragSongId(null);
                  setDragOverSongId(null);
                }}
                onClick={() => {
                  if (reorderMode) return;
                  onSelect(song.id);
                  onClose?.();
                }}
                className={`group rounded-lg p-2.5 border transition ${
                  reorderMode ? "cursor-default" : "cursor-pointer"
                } ${
                  isDragOver
                    ? "border-sky-400 bg-sky-500/15"
                    : active
                    ? "bg-slate-800/90 border-sky-500/60 shadow-sm"
                    : "bg-slate-900/40 border-slate-800/60 hover:bg-slate-800/50 hover:border-slate-700"
                }`}
              >
                <div className="flex items-start justify-between gap-1.5">
                  <div className="flex items-start gap-1.5 min-w-0 flex-1">
                    {!isMobile && (
                      <span
                        className="mt-0.5 text-slate-600 group-hover:text-slate-400 cursor-grab shrink-0"
                        title="拖曳調整順序"
                      >
                        <GripVertical className="w-3.5 h-3.5" />
                      </span>
                    )}
                    <div className="min-w-0 flex-1">
                      <div className={`text-sm font-semibold truncate ${active ? "text-white" : "text-slate-200"}`}>
                        {activePlaylist && (
                          <span className="text-[11px] font-mono text-amber-300 mr-1.5">
                            {idx + 1}.
                          </span>
                        )}
                        {song.title}
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5 font-mono truncate whitespace-nowrap">
                        {Math.round(song.primary_bpm)} BPM · {song.total_bars} 小節 · {fmtDur(song.duration_sec)}
                      </div>
                    </div>
                  </div>

                  {reorderMode ? (
                    <div
                      className="flex items-center gap-1 shrink-0"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => moveSong(idx, -1)}
                        aria-label="上移一格"
                        title="上移"
                        className="p-2 sm:p-1.5 rounded-md bg-slate-800 border border-slate-700 text-slate-200 hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                      >
                        <ArrowUp className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === displayedSongs.length - 1}
                        onClick={() => moveSong(idx, 1)}
                        aria-label="下移一格"
                        title="下移"
                        className="p-2 sm:p-1.5 rounded-md bg-slate-800 border border-slate-700 text-slate-200 hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed cursor-pointer"
                      >
                        <ArrowDown className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                      </button>
                    </div>
                  ) : (
                    <fieldset disabled={offline} title={offline?"需要連線":undefined} className="disabled:opacity-40 flex items-center gap-0.5 shrink-0">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setAssigningSongId((cur) => (cur === song.id ? null : song.id));
                        }}
                        title="加入或移出播放清單"
                        className={`p-2 sm:p-1.5 rounded transition cursor-pointer ${
                          assigningThis
                            ? "bg-amber-500/20 text-amber-300"
                            : "hover:bg-slate-700 text-slate-400 hover:text-amber-300 opacity-85 lg:opacity-0 lg:group-hover:opacity-100"
                        }`}
                      >
                        <FolderPlus className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                      </button>
                      {!offline && song.has_pdf && (
                        <a
                          href={exportUrl(song.id, "pdf", true)}
                          onClick={(e) => e.stopPropagation()}
                          title="下載鼓譜 PDF"
                          className="p-2 sm:p-1.5 rounded hover:bg-slate-700 text-slate-400 hover:text-sky-300 transition"
                        >
                          <FileDown className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                        </a>
                      )}
                      {activePlaylist ? (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleSongInPlaylist(activePlaylist, song.id);
                          }}
                          title={`從「${activePlaylist.name}」移出`}
                          className="p-2 sm:p-1.5 rounded hover:bg-rose-950/70 text-slate-500 hover:text-rose-300 opacity-85 lg:opacity-0 lg:group-hover:opacity-100 transition cursor-pointer"
                        >
                          <X className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                        </button>
                      ) : !demoMode ? (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onDelete(song.id, song.title);
                          }}
                          title="刪除歌曲專案"
                          className="p-2 sm:p-1.5 rounded hover:bg-rose-950/70 text-slate-500 hover:text-rose-400 opacity-80 lg:opacity-0 lg:group-hover:opacity-100 transition cursor-pointer"
                        >
                          <Trash2 className="w-4 h-4 sm:w-3.5 sm:h-3.5" />
                        </button>
                      ) : null}
                    </fieldset>
                  )}
                </div>

                {!demoMode && !reorderMode && <DownloadButton song={song}/>}
                {assigningThis && (
                  <div
                    onClick={(e) => e.stopPropagation()}
                    className="mt-2 pt-2 border-t border-slate-800/90 flex flex-wrap items-center gap-1.5"
                  >
                    {playlists.length === 0 ? (
                      <button
                        type="button"
                        onClick={() => {
                          setAssigningSongId(null);
                          setPendingSeedSongId(song.id);
                          setCreatingPlaylist(true);
                          setNewPlaylistName("");
                        }}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-sky-500/20 border border-sky-500/40 text-[11px] font-semibold text-sky-300 cursor-pointer"
                      >
                        <Plus className="w-3 h-3" />
                        建立播放清單並加入此曲
                      </button>
                    ) : (
                      playlists.map((pl) => {
                        const member = pl.song_ids.includes(song.id);
                        return (
                          <button
                            key={pl.id}
                            type="button"
                            onClick={() => toggleSongInPlaylist(pl, song.id)}
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border transition cursor-pointer ${
                              member
                                ? "bg-amber-400/20 text-amber-200 border-amber-400/50"
                                : "bg-slate-800 text-slate-400 border-slate-700 hover:text-slate-200"
                            }`}
                          >
                            {member && <Check className="w-3 h-3" />}
                            <span>{pl.name}</span>
                          </button>
                        );
                      })
                    )}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </aside>
  );

  if (isMobile) {
    return (
      <div className="fixed inset-0 z-50 flex">
        {content}
        <div
          className="flex-1 bg-black/60 backdrop-blur-xs"
          onClick={onClose}
          aria-hidden="true"
        />
      </div>
    );
  }

  return content;
}
