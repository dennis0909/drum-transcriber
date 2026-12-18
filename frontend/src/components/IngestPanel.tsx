import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, FileAudio, Link2, ListPlus, Loader2, Sparkles, UploadCloud, X } from "lucide-react";
import { submitBatch } from "../api/client";
import type { JobState } from "../types/score";
import { BatchQueue, type StoredBatch } from "./BatchQueue";

interface IngestPanelProps {
  /** A song finished analysing: refresh the library list without leaving this panel. */
  onSongDone: (job: JobState) => void;
  /** Open a song in the workbench. */
  onOpenSong: (projectId: string) => void;
}

interface StagedFile {
  id: number;
  file: File;
  title: string;
}

const ALLOWED_EXTS = [".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"];
const STORAGE_KEY = "drumforge.batches.v1";
const KEEP_BATCH_MS = 3 * 24 * 3600 * 1000;

function extOf(name: string): string {
  const i = name.lastIndexOf(".");
  return i >= 0 ? name.slice(i).toLowerCase() : "";
}

function stemOf(name: string): string {
  return name.replace(/\.[^.]+$/, "");
}

function loadBatches(): StoredBatch[] {
  try {
    const raw = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "[]") as StoredBatch[];
    return raw.filter((b) => Date.now() - b.createdAt < KEEP_BATCH_MS).slice(0, 8);
  } catch {
    return [];
  }
}

export function IngestPanel({ onSongDone, onOpenSong }: IngestPanelProps) {
  const [dragOver, setDragOver] = useState(false);
  const [files, setFiles] = useState<StagedFile[]>([]);
  const [urlText, setUrlText] = useState("");
  const [urlTitles, setUrlTitles] = useState<Record<string, string>>({});
  const [bpmHint, setBpmHint] = useState<"auto" | "1x" | "2x">("auto");
  const [allowDup, setAllowDup] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [batches, setBatches] = useState<StoredBatch[]>(loadBatches);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const nextId = useRef(1);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(batches));
  }, [batches]);

  const urlItems = useMemo(() => {
    const seen = new Set<string>();
    const out: string[] = [];
    for (const line of urlText.split("\n")) {
      const u = line.trim();
      if (u && !seen.has(u)) {
        seen.add(u);
        out.push(u);
      }
    }
    return out;
  }, [urlText]);

  const addFiles = useCallback((incoming: FileList | File[] | null) => {
    if (!incoming) return;
    const skipped: string[] = [];
    const fresh: StagedFile[] = [];
    for (const f of Array.from(incoming)) {
      if (!ALLOWED_EXTS.includes(extOf(f.name))) {
        skipped.push(f.name);
        continue;
      }
      fresh.push({ id: nextId.current++, file: f, title: stemOf(f.name) });
    }
    setFiles((prev) => {
      const key = (f: File) => `${f.name}|${f.size}|${f.lastModified}`;
      const have = new Set(prev.map((p) => key(p.file)));
      return [...prev, ...fresh.filter((p) => !have.has(key(p.file)))];
    });
    setNotice(skipped.length > 0 ? `已略過不支援的格式：${skipped.join("、")}` : null);
    setErrorMsg(null);
  }, []);

  const total = files.length + urlItems.length;

  async function handleSubmit() {
    if (total === 0) {
      setErrorMsg("請先選擇／拖曳音樂檔，或貼上至少一個連結。");
      return;
    }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const res = await submitBatch(
        files.map((f) => ({ file: f.file, title: f.title })),
        urlItems.map((u) => ({ url: u, title: urlTitles[u] ?? "" })),
        bpmHint,
        allowDup
      );
      const batch: StoredBatch = {
        batchId: res.batch_id,
        createdAt: Date.now(),
        jobIds: res.accepted.map((j) => j.job_id),
        rejected: res.rejected,
        autoOpen: false,
      };
      setBatches((prev) => [batch, ...prev].slice(0, 8));
      const rejected = new Set(res.rejected.map(item=>item.name));
      const submitted = new Set(files.map(f=>f.id));
      setFiles(prev=>prev.filter(f=>!submitted.has(f.id) || rejected.has(f.file.name)));
      setUrlText(prev=>prev.split("\n").filter(line=>!urlItems.includes(line.trim()) || rejected.has(line.trim())).join("\n"));
      setNotice(rejected.size ? "未受理的項目仍留在表單，請確認原因後再送出。" : null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "送出失敗");
    } finally {
      setSubmitting(false);
    }
  }

  function handleJobDone(job: JobState) {
    onSongDone(job);

  }

  return (
    <div className="max-w-3xl mx-auto py-5 px-3.5 pb-24 sm:py-8 sm:px-6 sm:pb-8">
      <div className="mb-5 sm:mb-6">
        <div className="inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30 mb-3">
          <Sparkles className="w-3.5 h-3.5" />
          Demucs + DrumSep + ADTOF + BeatThis AI 分析
        </div>
        <h2 className="text-xl sm:text-2xl font-bold text-white">新增歌曲 — 一次加入多首，依序分析並產出鼓譜</h2>
        <p className="text-sm text-slate-400 mt-1">
          可同時拖曳多個音檔、貼上多個公開音樂／影片連結（每行一個）。每首都會依序排隊分析（同一時間只跑一首），重新啟動服務後排程仍會保留。
        </p>
      </div>

      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 sm:p-6 space-y-5 shadow-xl">
        {/* Files */}
        <div className="space-y-3">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".mp3,.wav,.m4a,.flac,.ogg,.opus,.aac,audio/*"
            className="hidden"
            onChange={(e) => {
              addFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              addFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`border-2 border-dashed rounded-xl text-center cursor-pointer transition ${
              files.length > 0 ? "p-4" : "p-8"
            } ${
              dragOver
                ? "border-sky-400 bg-sky-500/10"
                : files.length > 0
                ? "border-emerald-500/50 bg-emerald-950/10"
                : "border-slate-700 hover:border-sky-500/60 hover:bg-slate-800/40"
            }`}
          >
            <div className="flex flex-col items-center gap-1.5">
              <UploadCloud className={`${files.length > 0 ? "w-6 h-6" : "w-10 h-10"} text-sky-400`} />
              <div className="text-sm font-semibold text-slate-200">
                {files.length > 0 ? "再拖曳或點擊加入更多音樂檔" : "將多個音樂檔拖曳至此，或點擊選擇檔案（可複選）"}
              </div>
              <div className="text-xs text-slate-500">支援 MP3 / WAV / M4A / FLAC / OGG / AAC</div>
            </div>
          </div>

          {files.length > 0 && (
            <ul className="space-y-2">
              {files.map((f) => (
                <li key={f.id} className="flex items-center gap-2.5 p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
                  <FileAudio className="w-5 h-5 text-emerald-400 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <input
                      type="text"
                      value={f.title}
                      onChange={(e) => setFiles((prev) => prev.map((p) => (p.id === f.id ? { ...p, title: e.target.value } : p)))}
                      placeholder="歌曲名稱（留空則使用檔名）"
                      className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-base sm:text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
                    />
                    <div className="text-[11px] text-slate-500 mt-1 truncate">
                      {f.file.name} • {(f.file.size / (1024 * 1024)).toFixed(2)} MB
                    </div>
                  </div>
                  <button
                    type="button"
                    title="移除"
                    onClick={() => setFiles((prev) => prev.filter((p) => p.id !== f.id))}
                    className="p-1.5 rounded-lg text-slate-500 hover:text-white hover:bg-slate-800 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* URLs */}
        <div className="space-y-2">
          <label className="flex items-center gap-1.5 text-xs font-semibold text-slate-300">
            <Link2 className="w-3.5 h-3.5" />
            音樂／影片連結（每行一個，可留空）
          </label>
          <textarea
            value={urlText}
            onChange={(e) => setUrlText(e.target.value)}
            rows={3}
            placeholder={"https://www.youtube.com/watch?v=...\nhttps://www.youtube.com/watch?v=...\n或音檔直連 URL"}
            className="w-full rounded-xl bg-slate-950 border border-slate-700 px-4 py-3 text-base sm:text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500 font-mono"
          />
          <p className="text-[11px] text-slate-500">
            支援 YouTube、SoundCloud、Bilibili 等公開影音連結或音檔直連；Spotify / Apple Music 等 DRM 加密平台無法直接擷取。
          </p>
          {urlItems.length > 0 && (
            <ul className="space-y-2">
              {urlItems.map((u) => (
                <li key={u} className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800 space-y-1.5">
                  <div className="text-[11px] text-slate-500 truncate font-mono">{u}</div>
                  <input
                    type="text"
                    value={urlTitles[u] ?? ""}
                    onChange={(e) => setUrlTitles((prev) => ({ ...prev, [u]: e.target.value }))}
                    placeholder="歌曲名稱（留空則自動擷取網頁標題）"
                    className="w-full rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-base sm:text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
                  />
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1.5">BPM 拍速記譜偏好（整批套用）</label>
            <select
              value={bpmHint}
              onChange={(e) => setBpmHint(e.target.value as "auto" | "1x" | "2x")}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3.5 py-2.5 text-base sm:text-sm text-white focus:outline-none focus:border-sky-500"
            >
              <option value="auto">自動偵測（推薦）</option>
              <option value="1x">偏好 1x 標準記譜（例如 86 BPM）</option>
              <option value="2x">偏好 2x 雙倍拍速（例如 173 BPM）</option>
            </select>
          </div>
          <label className="flex items-start gap-2.5 text-xs text-slate-300 sm:mt-6 cursor-pointer">
            <input
              type="checkbox"
              checked={allowDup}
              onChange={(e) => setAllowDup(e.target.checked)}
              className="mt-0.5 accent-sky-500"
            />
            <span>
              允許重複匯入
              <span className="block text-[11px] text-slate-500">預設會擋下與曲庫內相同的音檔或連結</span>
            </span>
          </label>
        </div>

        {notice && (
          <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-950/40 border border-amber-500/30 text-amber-200 text-xs">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
            <span>{notice}</span>
          </div>
        )}
        {errorMsg && (
          <div className="flex items-start gap-2.5 p-3.5 rounded-xl bg-rose-950/50 border border-rose-500/40 text-rose-200 text-xs">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
            <span>{errorMsg}</span>
          </div>
        )}

        <div className="flex items-center justify-between gap-3">
          <div className="text-xs text-slate-400">
            {total > 0 ? `已選 ${files.length} 個檔案、${urlItems.length} 個連結` : "尚未選擇任何歌曲"}
          </div>
          <button
            type="button"
            disabled={submitting || total === 0}
            onClick={handleSubmit}
            className="flex items-center justify-center gap-2 px-6 py-3 sm:py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 disabled:cursor-not-allowed text-slate-950 font-bold text-sm transition shadow-lg shadow-sky-500/20 cursor-pointer"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <ListPlus className="w-4 h-4" />}
            {submitting ? "上傳中..." : total > 1 ? `加入排程（${total} 首）` : "開始分析並產出鼓譜 PDF"}
          </button>
        </div>
      </div>

      <BatchQueue
        batches={batches}
        onDismiss={(id) => setBatches((prev) => prev.filter((b) => b.batchId !== id))}
        onOpenSong={onOpenSong}
        onJobDone={handleJobDone}
      />
    </div>
  );
}
