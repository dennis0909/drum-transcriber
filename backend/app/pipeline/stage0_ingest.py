"""Stage 0: URL link audio ingestion via yt-dlp + FFmpeg."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def validate_audio_url(url: str) -> str:
    """Validate that url is a well-formed http/https URL with a hostname."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("連結不可為空。")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"不支援的連結協定 ({parsed.scheme or '無'})，僅支援 http:// 或 https:// 公開音樂/影片連結。")
    if not parsed.netloc or "." not in parsed.hostname if parsed.hostname else True:
        # Allow localhost for local testing too if explicit host
        if not parsed.hostname:
            raise ValueError("連結格式無效，缺少網域名稱。")
    return cleaned


def ingest_audio_url(
    url: str,
    target_dir: Path,
    title_override: Optional[str] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[Path, str]:
    """Download and extract MP3 audio from a public URL using yt-dlp + FFmpeg."""
    import yt_dlp

    cleaned_url = validate_audio_url(url)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale source.* files in target_dir before download
    for old in target_dir.glob("source.*"):
        old.unlink(missing_ok=True)

    if progress_cb:
        progress_cb("Stage 0: 正在解析連結資訊並擷取音軌...", 0.08)

    def _hook(d: dict) -> None:
        if not progress_cb:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            frac = 0.1 + 0.65 * (downloaded / total) if total > 0 else 0.35
            progress_cb("Stage 0: 正在下載音訊串流...", min(0.75, float(frac)))
        elif status == "finished":
            progress_cb("Stage 0: 下載完成，正在以 FFmpeg 轉檔為 MP3...", 0.82)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": str(target_dir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [_hook],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(cleaned_url, download=True)
    except Exception as exc:
        msg = str(exc)
        if "DRM" in msg or "Sign in" in msg or "Private" in msg or "Unsupported URL" in msg:
            raise RuntimeError(
                f"無法擷取此連結（可能受 DRM 保護、需登入或為不支援的平台）：{msg}"
            ) from exc
        raise RuntimeError(f"下載音軌失敗：{msg}") from exc

    extracted_title = (title_override or "").strip() or (info.get("title") if isinstance(info, dict) else None) or "未命名曲目"

    mp3_path = target_dir / "source.mp3"
    if mp3_path.exists() and mp3_path.stat().st_size > 4096:
        if progress_cb:
            progress_cb(f"Stage 0 完成：已取得《{extracted_title}》音檔", 1.0)
        return mp3_path, str(extracted_title)

    # Fallback if yt-dlp saved another valid audio file
    for cand in sorted(target_dir.glob("source.*")):
        if cand.stat().st_size > 4096:
            if progress_cb:
                progress_cb(f"Stage 0 完成：已取得《{extracted_title}》音檔", 1.0)
            return cand, str(extracted_title)

    raise RuntimeError("無法取得有效音檔，請確認連結是否為可公開播放的音訊或影片。")
