import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Clock, ExternalLink, Loader2, Music2, X, XCircle } from "lucide-react";
import { cancelJob, fetchJobs } from "../api/client";
import type { JobState, RejectedItem } from "../types/score";

export interface StoredBatch {
  batchId: string;
  createdAt: number;
  jobIds: string[];
  rejected: RejectedItem[];
  /** Single-song batches jump into the finished song, like the old single upload did. */
  autoOpen: boolean;
}

interface BatchQueueProps {
  batches: StoredBatch[];
  onDismiss: (batchId: string) => void;
  onOpenSong: (projectId: string) => void;
  onJobDone: (job: JobState, batch: StoredBatch) => void;
}

const MAX_SSE = 4;
const POLL_MS = 2500;

const STAGE_LABELS: Record<number, string> = {
  0: "連結擷取",
  1: "AI 鼓軌分離",
  2: "節拍與段落",
  3: "全套件採譜",
  4: "混音與 MIDI",
  5: "輸出 PDF",
};

function isTerminal(status: JobState["status"]): boolean {
  return status === "done" || status === "error" || status === "cancelled";
}

function statusLabel(job: JobState): string {
  switch (job.status) {
    case "queued":
      return job.queue_position ? `排隊中 · 第 ${job.queue_position} 順位` : "排隊中";
    case "running":
      return job.waiting_for_lock
        ? "等待另一個分析完成..."
        : `${STAGE_LABELS[job.stage] ?? "分析中"} · ${Math.round(job.progress * 100)}%`;
    case "done":
      return "完成";
    case "error":
      return "失敗";
    default:
      return "已取消";
  }
}

export function BatchQueue({ batches, onDismiss, onOpenSong, onJobDone }: BatchQueueProps) {
  const [jobs, setJobs] = useState<Record<string, JobState>>({});
  const [actionError, setActionError] = useState<string | null>(null);

  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;
  const batchesRef = useRef(batches);
  batchesRef.current = batches;
  const onJobDoneRef = useRef(onJobDone);
  onJobDoneRef.current = onJobDone;
  const seenStatus = useRef(new Map<string, JobState["status"]>());
  const sources = useRef(new Map<string, EventSource>());

  const mergeJobs = useCallback((incoming: JobState[]) => {
    setJobs((prev) => {
      const next = { ...prev };
      for (const j of incoming) {
        const old = prev[j.job_id];
        if (old && (j.updated_at < old.updated_at || (isTerminal(old.status) && !isTerminal(j.status)))) continue;
        next[j.job_id] = { ...j, queue_position: j.status === "queued" ? j.queue_position ?? old?.queue_position ?? null : null };
      }
      return next;
    });
  }, []);

  // Poll /api/jobs?batch_id= for every batch that still has unfinished (or not yet loaded) jobs.
  const batchKey = batches.map((b) => b.batchId).join(",");
  useEffect(() => {
    let stopped = false;
    let timer: number | undefined;
    const tick = async () => {
      const open = batchesRef.current.filter((b) =>
        b.jobIds.some((id) => {
          const j = jobsRef.current[id];
          return !j || !isTerminal(j.status);
        })
      );
      await Promise.all(
        open.map((b) =>
          fetchJobs(b.batchId)
            .then((list) => {
              mergeJobs(list);
              const have = new Set(list.map((j) => j.job_id));
              const lost = b.jobIds.filter((id) => !have.has(id) && !jobsRef.current[id]);
              if (lost.length > 0) {
                const now = Date.now() / 1000;
                mergeJobs(
                  lost.map((id) => ({
                    job_id: id, project_id: "", title: "（任務已不在伺服器上）", source_type: "upload" as const,
                    status: "error" as const, stage: 0, total_stages: 5, progress: 0,
                    message: "伺服器上找不到此任務（可能已被清除）", created_at: now, updated_at: now,
                  }))
                );
              }
            })
            .catch(() => undefined)
        )
      );
      if (!stopped) timer = window.setTimeout(tick, POLL_MS);
    };
    void tick();
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [batchKey, mergeJobs]);

  // At most MAX_SSE live EventSources (running jobs first, then the head of the queue); polling covers the rest.
  useEffect(() => {
    const live = Object.values(jobs).filter((j) => !isTerminal(j.status));
    live.sort((a, b) => {
      const ra = a.status === "running" ? 0 : 1;
      const rb = b.status === "running" ? 0 : 1;
      return ra - rb || (a.queue_position ?? 0) - (b.queue_position ?? 0) || a.created_at - b.created_at;
    });
    const wanted = new Set(live.slice(0, MAX_SSE).map((j) => j.job_id));
    for (const [id, es] of sources.current) {
      if (!wanted.has(id)) {
        es.close();
        sources.current.delete(id);
      }
    }
    for (const id of wanted) {
      if (sources.current.has(id)) continue;
      const es = new EventSource(`/api/jobs/${encodeURIComponent(id)}/events`);
      es.onmessage = (evt) => {
        try {
          const next: JobState = JSON.parse(evt.data);
          mergeJobs([next]);
          if (isTerminal(next.status)) {
            es.close();
            sources.current.delete(id);
          }
        } catch {
          // ignore malformed frame
        }
      };
      sources.current.set(id, es);
    }
  }, [jobs, mergeJobs]);

  useEffect(() => {
    const map = sources.current;
    return () => {
      for (const es of map.values()) es.close();
      map.clear();
    };
  }, []);

  // Tell the parent once when a job turns "done" while this view is open.
  useEffect(() => {
    for (const job of Object.values(jobs)) {
      const prev = seenStatus.current.get(job.job_id);
      seenStatus.current.set(job.job_id, job.status);
      if (prev !== "done" && job.status === "done") {
        const batch = batchesRef.current.find((b) => b.jobIds.includes(job.job_id));
        if (batch && (prev !== undefined || Date.now()-batch.createdAt < 60000)) onJobDoneRef.current(job, batch);
      }
    }
  }, [jobs]);

  function handleCancel(job: JobState) {
    setActionError(null);
    cancelJob(job.job_id)
      .then((j) => mergeJobs([j]))
      .catch((err) => setActionError(err instanceof Error ? err.message : "取消失敗"));
  }

  if (batches.length === 0) return null;

  return (
    <div className="mt-6 space-y-4">
      {actionError && (
        <div className="flex items-start gap-2.5 p-3 rounded-xl bg-rose-950/50 border border-rose-500/40 text-rose-200 text-xs">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
          <span>{actionError}</span>
        </div>
      )}
      {batches.map((batch) => {
        const list = batch.jobIds.map((id) => jobs[id]).filter((j): j is JobState => Boolean(j));
        const count = (pred: (j: JobState) => boolean) => list.filter(pred).length;
        const done = count((j) => j.status === "done");
        const running = count((j) => j.status === "running");
        const queued = count((j) => j.status === "queued");
        const failed = count((j) => j.status === "error");
        const cancelled = count((j) => j.status === "cancelled");
        return (
          <section key={batch.batchId} className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 sm:p-5 space-y-3">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <div className="text-sm font-bold text-white">
                  批次 · {new Date(batch.createdAt).toLocaleTimeString("zh-TW", { hour: "2-digit", minute: "2-digit" })}
                  <span className="ml-2 text-xs font-normal text-slate-400">共 {batch.jobIds.length} 首</span>
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5 flex flex-wrap gap-x-3">
                  <span className="text-emerald-300">完成 {done}</span>
                  <span className="text-sky-300">分析中 {running}</span>
                  <span>排隊 {queued}</span>
                  {failed > 0 && <span className="text-rose-300">失敗 {failed}</span>}
                  {cancelled > 0 && <span>已取消 {cancelled}</span>}
                  {batch.rejected.length > 0 && <span className="text-amber-300">未加入 {batch.rejected.length}</span>}
                </div>
              </div>
              <button
                type="button"
                title="從列表移除（不影響已排程的分析）"
                onClick={() => onDismiss(batch.batchId)}
                className="p-1.5 rounded-lg text-slate-500 hover:text-white hover:bg-slate-800 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <ul className="space-y-2">
              {list.map((job) => (
                <li key={job.job_id} className="rounded-xl bg-slate-950/70 border border-slate-800 p-3 space-y-2">
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5 min-w-0">
                      {job.status === "done" ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                      ) : job.status === "error" ? (
                        <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                      ) : job.status === "cancelled" ? (
                        <XCircle className="w-4 h-4 text-slate-500 shrink-0" />
                      ) : job.status === "queued" ? (
                        <Clock className="w-4 h-4 text-slate-400 shrink-0" />
                      ) : job.waiting_for_lock ? (
                        <Clock className="w-4 h-4 text-amber-300 shrink-0" />
                      ) : (
                        <Loader2 className="w-4 h-4 text-sky-400 animate-spin shrink-0" />
                      )}
                      <div className="min-w-0">
                        <div className="text-sm font-semibold text-white truncate">{job.title}</div>
                        <div className={`text-[11px] truncate ${job.status === "error" ? "text-rose-300" : "text-slate-400"}`}>
                          {statusLabel(job)}
                          {job.status === "error" && job.error ? ` · ${job.error}` : ""}
                        </div>
                      </div>
                    </div>
                    <div className="shrink-0 flex items-center gap-2">
                      {job.status === "queued" && (
                        <button
                          type="button"
                          onClick={() => handleCancel(job)}
                          className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border border-slate-700 text-slate-300 hover:border-rose-500/60 hover:text-rose-300 cursor-pointer"
                        >
                          取消
                        </button>
                      )}
                      {job.status === "done" && (
                        <button
                          type="button"
                          onClick={() => onOpenSong(job.project_id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 hover:bg-emerald-500/25 cursor-pointer"
                        >
                          <ExternalLink className="w-3 h-3" />
                          開啟鼓譜
                        </button>
                      )}
                    </div>
                  </div>
                  {(job.status === "running" || job.status === "queued") && (
                    <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden border border-slate-800">
                      <div
                        className={`h-full transition-all duration-300 ${job.waiting_for_lock ? "bg-amber-400/70" : "bg-gradient-to-r from-sky-500 to-cyan-400"}`}
                        style={{ width: `${job.status === "queued" ? 0 : Math.max(3, Math.round(job.progress * 100))}%` }}
                      />
                    </div>
                  )}
                </li>
              ))}
            </ul>

            {batch.rejected.length > 0 && (
              <ul className="space-y-1.5">
                {batch.rejected.map((r, i) => (
                  <li key={`${r.name}-${i}`} className="flex items-start gap-2 p-2.5 rounded-lg bg-amber-950/30 border border-amber-500/30 text-xs text-amber-200">
                    <Music2 className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
                    <div className="min-w-0">
                      <div className="font-semibold truncate">{r.name}</div>
                      <div className="text-amber-300/90">{r.reason}</div>
                      {r.existing_project_id && (
                        <button
                          type="button"
                          onClick={() => onOpenSong(r.existing_project_id as string)}
                          className="mt-1 underline underline-offset-2 text-amber-200 hover:text-white cursor-pointer"
                        >
                          開啟現有歌曲
                        </button>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </section>
        );
      })}
    </div>
  );
}
