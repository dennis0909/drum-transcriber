import { useEffect, useState } from "react";

export type LayoutPreference = "auto" | "mobile" | "desktop";

export interface DeviceMode {
  isMobileViewport: boolean;
  isTouchDevice: boolean;
  isMobileUA: boolean;
  isMobileUI: boolean;
  layoutPref: LayoutPreference;
  setLayoutPref: (pref: LayoutPreference) => void;
}

const STORAGE_KEY = "drumforge_layout_pref";

function readInitialPref(): LayoutPreference {
  if (typeof window === "undefined") return "auto";
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === "mobile" || raw === "desktop" || raw === "auto") return raw;
  } catch {
    // ignore storage restriction
  }
  return "auto";
}

function detectMobileUA(): boolean {
  if (typeof navigator === "undefined") return false;
  return /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
}

/** Detect mobile/touch screen automatically with optional manual desktop/mobile override. */
export function useDeviceMode(): DeviceMode {
  const [layoutPref, setLayoutPrefState] = useState<LayoutPreference>(readInitialPref);
  const [isMobileViewport, setIsMobileViewport] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.matchMedia("(max-width: 1023px)").matches : false
  );
  const [isTouchDevice, setIsTouchDevice] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.matchMedia("(pointer: coarse)").matches : false
  );
  const [isMobileUA] = useState<boolean>(detectMobileUA);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const vpQuery = window.matchMedia("(max-width: 1023px)");
    const ptrQuery = window.matchMedia("(pointer: coarse)");

    const sync = () => {
      setIsMobileViewport(vpQuery.matches);
      setIsTouchDevice(ptrQuery.matches);
    };
    sync();

    vpQuery.addEventListener("change", sync);
    ptrQuery.addEventListener("change", sync);
    window.addEventListener("orientationchange", sync);
    return () => {
      vpQuery.removeEventListener("change", sync);
      ptrQuery.removeEventListener("change", sync);
      window.removeEventListener("orientationchange", sync);
    };
  }, []);

  function setLayoutPref(pref: LayoutPreference) {
    setLayoutPrefState(pref);
    try {
      window.localStorage.setItem(STORAGE_KEY, pref);
    } catch {
      // ignore storage restriction
    }
  }

  const autoMobile = isMobileViewport || (isTouchDevice && isMobileUA && typeof window !== "undefined" && window.innerWidth < 1180);
  const isMobileUI = layoutPref === "mobile" ? true : layoutPref === "desktop" ? false : autoMobile;

  return {
    isMobileViewport,
    isTouchDevice,
    isMobileUA,
    isMobileUI,
    layoutPref,
    setLayoutPref,
  };
}
