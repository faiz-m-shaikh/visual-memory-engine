import { useEffect, useRef, useState } from "react";
import { formatTimestamp } from "@/lib/format";

const HOLD_MS = 350;

interface ShutterProps {
  disabled: boolean;
  onPhoto: () => void;
  onRecordStart: () => void;
  onRecordStop: () => void;
}

/** One button: a click takes a photo, holding it records until it is let go. */
export function Shutter({ disabled, onPhoto, onRecordStart, onRecordStop }: ShutterProps) {
  const [seconds, setSeconds] = useState<number | null>(null);
  const hold = useRef<ReturnType<typeof setTimeout> | null>(null);
  const recording = seconds !== null;
  // State lags a render behind; letting go right as recording starts must still stop it.
  const running = useRef(false);
  const stop = useRef(onRecordStop);
  useEffect(() => {
    stop.current = onRecordStop;
  });

  useEffect(() => {
    if (!recording) return;
    const timer = setInterval(() => setSeconds((current) => (current ?? 0) + 1), 1000);
    // Letting go outside the window, or leaving it, must not record forever.
    const onBlur = () => {
      if (!running.current) return;
      running.current = false;
      setSeconds(null);
      stop.current();
    };
    window.addEventListener("blur", onBlur);
    return () => {
      clearInterval(timer);
      window.removeEventListener("blur", onBlur);
    };
  }, [recording]);

  const press = () => {
    if (disabled || hold.current !== null || running.current) return;
    hold.current = setTimeout(() => {
      hold.current = null;
      running.current = true;
      setSeconds(0);
      onRecordStart();
    }, HOLD_MS);
  };
  const release = () => {
    if (hold.current !== null) {
      clearTimeout(hold.current);
      hold.current = null;
      onPhoto();
    } else if (running.current) {
      running.current = false;
      setSeconds(null);
      onRecordStop();
    }
  };
  const isPressKey = (key: string) => key === " " || key === "Enter";

  return (
    <div className="flex flex-col items-center gap-2">
      <button
        type="button"
        disabled={disabled}
        aria-label="Click for a photo, hold to record"
        onPointerDown={(event) => {
          if (event.button !== 0) return;
          event.currentTarget.setPointerCapture?.(event.pointerId);
          press();
        }}
        onPointerUp={release}
        onPointerCancel={release}
        onContextMenu={(event) => event.preventDefault()}
        onKeyDown={(event) => {
          if (!isPressKey(event.key)) return;
          event.preventDefault();
          if (!event.repeat) press();
        }}
        onKeyUp={(event) => {
          if (!isPressKey(event.key)) return;
          event.preventDefault();
          release();
        }}
        className="flex size-20 touch-none items-center justify-center rounded-full border-4 border-white select-none disabled:opacity-40"
      >
        <span
          className={`transition-all duration-200 ${
            recording ? "size-8 rounded-[6px] bg-[#ff3b30]" : "size-15 rounded-full bg-white"
          }`}
        />
      </button>
      <p className="h-5 text-sm text-white/80 tabular-nums" aria-live="polite">
        {recording ? `Recording ${formatTimestamp(seconds * 1000)}` : "Click for a photo, hold to record"}
      </p>
    </div>
  );
}
