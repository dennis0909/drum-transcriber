import { useLayoutEffect, useRef } from "react";

type Transport = {
  title: string;
  duration: number;
  rate: number;
  playing: boolean;
  busy: boolean;
  position: () => number;
  play: () => void;
  pause: () => void;
  stop: () => void;
  seek: (time: number) => void;
};

type PlaybackNavigator = Navigator & { audioSession?: { type: string } };

// Browser support varies by action, especially on iOS. An unsupported system
// control must never break the underlying audio transport.
function optional(action: () => void) {
  try { action(); } catch { /* unavailable on this browser or output route */ }
}

export function useBackgroundPlayback(transport: Transport) {
  const current = useRef(transport);
  const active = useRef(false);
  const restoreAudio = useRef<(() => void) | null>(null);
  const cleanup = useRef<(() => void) | null>(null);

  function position() {
    if (!active.current) return;
    const t = current.current;
    if (!(t.duration > 0 && Number.isFinite(t.duration))) return;
    optional(() => navigator.mediaSession?.setPositionState?.({
      duration: t.duration, playbackRate: t.rate,
      position: Math.max(0, Math.min(t.position(), t.duration)),
    }));
  }

  // Claim playback in the user gesture, before decoding or count-in.
  function activate() {
    if (!restoreAudio.current) optional(() => {
      const session = (navigator as PlaybackNavigator).audioSession;
      if (!session) return;
      const before = session.type;
      session.type = "playback";
      restoreAudio.current = () => {
        if (session.type === "playback") session.type = before;
      };
    });
    if (active.current) return;
    active.current = true;
    const media = navigator.mediaSession;
    if (!media) return;
    optional(() => {
      media.metadata = new MediaMetadata({ title: current.current.title, artist: "DrumForge AI" });
    });
    const seek = (time: number) => {
      if (!Number.isFinite(time) || current.current.busy) return;
      current.current.seek(Math.max(0, Math.min(current.current.duration, time)));
      position();
    };
    const actions: [MediaSessionAction, MediaSessionActionHandler][] = [
      ["play", () => current.current.play()],
      ["pause", () => current.current.pause()],
      ["stop", () => current.current.stop()],
      ["seekto", d => { if (d.seekTime != null) seek(d.seekTime); }],
      ["seekbackward", d => seek(current.current.position() - (d.seekOffset ?? 10))],
      ["seekforward", d => seek(current.current.position() + (d.seekOffset ?? 10))],
    ];
    for (const [action, handler] of actions) optional(() => media.setActionHandler(action, handler));
    cleanup.current = () => {
      for (const [action] of actions) optional(() => media.setActionHandler(action, null));
      optional(() => media.setPositionState?.());
      optional(() => { media.playbackState = "none"; });
      optional(() => { media.metadata = null; });
    };
  }

  function releaseAudio() {
    if (restoreAudio.current) optional(restoreAudio.current);
    restoreAudio.current = null;
  }

  useLayoutEffect(() => { current.current = transport; });
  useLayoutEffect(() => {
    if (!active.current) return;
    if (!transport.playing && !transport.busy) releaseAudio();
    optional(() => {
      if (navigator.mediaSession)
        navigator.mediaSession.playbackState = transport.playing ? "playing" : "paused";
    });
    position();
  }, [transport.playing, transport.busy, transport.rate, transport.duration]);
  useLayoutEffect(() => () => {
    active.current = false;
    cleanup.current?.();
    cleanup.current = null;
    releaseAudio();
  }, []);
  return { activate, position };
}
