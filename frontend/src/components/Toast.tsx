import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";

type Tone = "neutral" | "error";
type Notify = (message: string, tone?: Tone) => void;

const ToastContext = createContext<Notify>(() => {});

export const useToast = () => useContext(ToastContext);

/** Turns a failed request into a message; pass as a mutation's `onError`. */
export function useErrorToast() {
  const notify = useToast();
  return useCallback((error: Error) => notify(error.message, "error"), [notify]);
}

let nextId = 0;

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<{ id: number; message: string; tone: Tone }[]>([]);
  const notify = useCallback<Notify>((message, tone = "neutral") => {
    const id = nextId++;
    setToasts((current) => [...current.slice(-2), { id, message, tone }]);
    const visibleMs = tone === "error" ? 7000 : 3500;
    setTimeout(() => setToasts((current) => current.filter((t) => t.id !== id)), visibleMs);
  }, []);

  // Dialogs live in the browser's top layer, above any z-index. Showing the list as
  // a popover puts it there too, and re-showing it moves it over the newest dialog.
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!toasts.length) return;
    const element = list.current;
    element?.showPopover?.();
    return () => element?.hidePopover?.();
  }, [toasts]);

  return (
    <ToastContext value={notify}>
      {children}
      <div
        ref={list}
        popover="manual"
        aria-live="polite"
        className="pointer-events-none fixed inset-auto bottom-6 left-1/2 m-0 -translate-x-1/2 flex-col items-center gap-2 overflow-visible bg-transparent p-0 open:flex"
      >
        {toasts.map((toast) => (
          <p
            key={toast.id}
            className={`max-w-sm rounded-md px-5 py-2.5 text-sm font-medium shadow-xl ${
              toast.tone === "error" ? "bg-danger text-canvas" : "bg-ink text-on-ink"
            }`}
          >
            {toast.message}
          </p>
        ))}
      </div>
    </ToastContext>
  );
}
