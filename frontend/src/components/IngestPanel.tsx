import { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileAudio, Link2, Loader2, Sparkles, UploadCloud } from "lucide-react";
import { submitUrlJob, uploadAudioJob } from "../api/client";
import type { JobState } from "../types/score";

interface IngestPanelProps {
  onJobCompleted: (projectId: string) => void;
}

const STAGE_NAMES_URL = [
  { stage: 0, label: "連結擷取" },
  { stage: 1, label: "AI 鼓軌分離" },
  { stage: 2, label: "節拍與段落" },
  { stage: 3, label: "全套件採譜" },
  { stage: 4, label: "混音與 MIDI" },
  { stage: 5, label: "輸出 PDF" },
];

const STAGE_NAMES_UPLOAD = STAGE_NAMES_URL.slice(1);

export function IngestPanel({ onJobCompleted }: IngestPanelProps) {
  const [mode, setMode] = useState<"upload" | "url">("upload");
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [url, setUrl] = useState("");
  const [title, setTitle] = useState("");
  const [bpmHint, setBpmHint] = useState<"auto" | "1x" | "2x">("auto");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobState | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!activeJob || activeJob.status === "done" || activeJob.status === "error") return;
    const timer = window.setInterval(() => {
      setElapsedSec(Math.max(0, Math.floor(Date.now() / 1000 - activeJob.created_at)));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status, activeJob?.created_at]);

  useEffect(() => {
    return () => {
      esRef.current?.close();
    };
  }, []);

  function subscribeJob(job: JobState) {
    esRef.current?.close();
    setActiveJob(job);
    setElapsedSec(0);

    const es = new EventSource(`/api/jobs/${encodeURIComponent(job.job_id)}/events`);
    esRef.current = es;
    es.onmessage = (evt) => {
      try {
        const next: JobState = JSON.parse(evt.data);
        setActiveJob(next);
        if (next.status === "done") {
          es.close();
          window.setTimeout(() => {
            onJobCompleted(next.project_id);
          }, 500);
        } else if (next.status === "error") {
          es.close();
        }
      } catch {
        // ignore parse error
      }
    };
    es.onerror = () => {
      // EventSource automatically reconnects unless closed; keep quiet unless terminal
    };
  }

  async function handleStartUpload() {
    if (!selectedFile) {
      setErrorMsg("請先選擇或拖曳一個音樂檔案。");
      return;
    }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const job = await uploadAudioJob(selectedFile, title, bpmHint);
      subscribeJob(job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "上傳失敗");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleStartUrl() {
    if (!url.trim()) {
      setErrorMsg("請貼上音樂或影片連結（http:// 或 https://）。");
      return;
    }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const job = await submitUrlJob(url, title, bpmHint);
      subscribeJob(job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "送出連結失敗");
    } finally {
      setSubmitting(false);
    }
  }

  const isRunning = activeJob && (activeJob.status === "queued" || activeJob.status === "running");
  const stages = activeJob?.source_type === "url" ? STAGE_NAMES_URL : STAGE_NAMES_UPLOAD;

  return (
    <div className="max-w-3xl mx-auto py-5 px-3.5 pb-24 sm:py-8 sm:px-6 sm:pb-8">
      <div className="mb-5 sm:mb-6">
        <div className="inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/30 mb-3">
          <Sparkles className="w-3.5 h-3.5" />
          Demucs + DrumSep + ADTOF + BeatThis AI 分析
        </div>
        <h1 className="text-xl sm:text-2xl font-bold text-white">新增歌曲 — 一鍵分析並產出五線鼓譜 PDF</h1>
        <p className="text-sm text-slate-400 mt-1">
          支援拖曳／選擇本機音檔，或直接貼上公開音樂／影片連結，自動分離鼓組並輸出 PDF、MIDI 與多軌對照試聽。
        </p>
      </div>

      {/* Mode Tabs */}
      <div className="flex gap-2 mb-5 p-1 bg-slate-900/90 border border-slate-800 rounded-xl w-full sm:w-fit">
        <button
          type="button"
          onClick={() => {
            setMode("upload");
            setErrorMsg(null);
          }}
          className={`flex-1 sm:flex-none flex items-center justify-center gap-2 px-4 py-2.5 sm:py-2 rounded-lg text-sm font-semibold transition cursor-pointer ${
            mode === "upload" ? "bg-sky-500 text-slate-950 shadow" : "text-slate-300 hover:text-white"
          }`}
        >
          <UploadCloud className="w-4 h-4" />
          上傳音樂檔
        </button>
        <button
          type="button"
          onClick={() => {
            setMode("url");
            setErrorMsg(null);
          }}
          className={`flex-1 sm:flex-none flex items-center justify-center gap-2 px-4 py-2.5 sm:py-2 rounded-lg text-sm font-semibold transition cursor-pointer ${
            mode === "url" ? "bg-sky-500 text-slate-950 shadow" : "text-slate-300 hover:text-white"
          }`}
        >
          <Link2 className="w-4 h-4" />
          貼上連結 (YouTube / 串流)
        </button>
      </div>

      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 sm:p-6 space-y-5 shadow-xl">
        {mode === "upload" ? (
          <div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp3,.wav,.m4a,.flac,.ogg,.opus,.aac,audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0] ?? null;
                setSelectedFile(f);
                if (f && !title.trim()) {
                  setTitle(f.name.replace(/\.[^.]+$/, ""));
                }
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
                const f = e.dataTransfer.files?.[0];
                if (f) {
                  setSelectedFile(f);
                  if (!title.trim()) setTitle(f.name.replace(/\.[^.]+$/, ""));
                }
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition ${
                dragOver
                  ? "border-sky-400 bg-sky-500/10"
                  : selectedFile
                  ? "border-emerald-500/60 bg-emerald-950/20"
                  : "border-slate-700 hover:border-sky-500/60 hover:bg-slate-800/40"
              }`}
            >
              {selectedFile ? (
                <div className="flex flex-col items-center gap-2">
                  <FileAudio className="w-10 h-10 text-emerald-400" />
                  <div className="text-sm font-semibold text-white">{selectedFile.name}</div>
                  <div className="text-xs text-slate-400">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • 點擊可更換檔案
                  </div>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-2">
                  <UploadCloud className="w-10 h-10 text-sky-400" />
                  <div className="text-sm font-semibold text-slate-200">將音樂檔拖曳至此，或點擊選擇檔案</div>
                  <div className="text-xs text-slate-500">支援 MP3 / WAV / M4A / FLAC / OGG / AAC</div>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-2">
            <label className="block text-xs font-semibold text-slate-300">音樂／影片連結 (URL)</label>
            <input
              type="url"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://www.youtube.com/watch?v=... 或音檔直連 URL"
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-4 py-3 text-base sm:text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
            />
            <p className="text-[11px] text-slate-500">
              支援 YouTube、SoundCloud、Bilibili 等公開影音連結或音檔直連；Spotify / Apple Music 等 DRM 加密平台無法直接擷取。
            </p>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1.5">歌曲名稱（選填）</label>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder={mode === "url" ? "留空則自動擷取網頁標題" : "留空則使用檔名"}
              className="w-full rounded-xl bg-slate-950 border border-slate-700 px-3.5 py-2.5 text-base sm:text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
            />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1.5">BPM 拍速記譜偏好</label>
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
        </div>

        {errorMsg && (
          <div className="flex items-start gap-2.5 p-3.5 rounded-xl bg-rose-950/50 border border-rose-500/40 text-rose-200 text-xs">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
            <span>{errorMsg}</span>
          </div>
        )}

        <div className="flex items-center justify-end">
          <button
            type="button"
            disabled={submitting || Boolean(isRunning)}
            onClick={mode === "upload" ? handleStartUpload : handleStartUrl}
            className="w-full sm:w-auto flex items-center justify-center gap-2 px-6 py-3 sm:py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 disabled:cursor-not-allowed text-slate-950 font-bold text-sm transition shadow-lg shadow-sky-500/20 cursor-pointer"
          >
            {submitting || isRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
            {isRunning ? "AI 分析進行中..." : "開始分析並產出鼓譜 PDF"}
          </button>
        </div>
      </div>

      {/* Live SSE Progress Card */}
      {activeJob && (
        <div className="mt-6 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-2.5 min-w-0">
              {activeJob.status === "done" ? (
                <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0" />
              ) : activeJob.status === "error" ? (
                <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
              ) : (
                <Loader2 className="w-5 h-5 text-sky-400 animate-spin shrink-0" />
              )}
              <div className="min-w-0">
                <div className="text-sm font-bold text-white truncate">{activeJob.title}</div>
                <div className="text-xs text-slate-400">{activeJob.message}</div>
              </div>
            </div>
            <div className="text-right shrink-0 font-mono text-xs text-slate-400">
              <div className="text-sky-300 font-bold text-sm">{Math.round(activeJob.progress * 100)}%</div>
              <div>{elapsedSec}s</div>
            </div>
          </div>

          <div className="w-full h-2.5 bg-slate-950 rounded-full overflow-hidden border border-slate-800">
            <div
              className={`h-full transition-all duration-300 ${
                activeJob.status === "error"
                  ? "bg-rose-500"
                  : activeJob.status === "done"
                  ? "bg-emerald-500"
                  : "bg-gradient-to-r from-sky-500 to-cyan-400"
              }`}
              style={{ width: `${Math.max(3, Math.round(activeJob.progress * 100))}%` }}
            />
          </div>

          <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
            {stages.map((st) => {
              const completed =
                activeJob.status === "done" || (activeJob.status === "running" && activeJob.stage > st.stage);
              const current = activeJob.status === "running" && activeJob.stage === st.stage;
              return (
                <div
                  key={st.stage}
                  className={`px-2.5 py-1.5 rounded-lg border text-[11px] font-medium text-center transition ${
                    completed
                      ? "bg-emerald-950/40 border-emerald-500/40 text-emerald-300"
                      : current
                      ? "bg-sky-950/60 border-sky-400/60 text-sky-200"
                      : "bg-slate-950/60 border-slate-800 text-slate-500"
                  }`}
                >
                  {st.label}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
