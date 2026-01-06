import { Settings as SettingsIcon } from "lucide-react";
import { useEffect } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate, useSearchParams } from "react-router";
import { queuedCount, useActivity, useLibrarySync } from "@/api/queries";
import { ModelNotice } from "@/components/ModelNotice";
import { ToastProvider } from "@/components/Toast";
import { isWeb } from "@/api/client";
import { DropTarget } from "@/features/import/DropTarget";
import { ImportProvider, useImport } from "@/features/import/ImportProvider";
import { Viewer } from "@/features/media/Viewer";
import { ViewerProvider } from "@/features/media/ViewerProvider";
import { ImageQueryProvider } from "@/features/search/ImageQueryProvider";
import { formatCount } from "@/lib/format";

const SECTIONS = [
  { to: "/", label: "Detect" },
  { to: "/library", label: "Library" },
  { to: "/how", label: "How it works" },
];

/** Every file on the Python server, reached from its library. */
const LIBRARY = [
  { to: "/media", label: "All files" },
  { to: "/search", label: "Search" },
  { to: "/objects", label: "Kinds of object" },
  { to: "/collections", label: "Collections" },
  { to: "/activity", label: "Progress" },
];

export function Shell() {
  return (
    <ToastProvider>
      <ImageQueryProvider>
        <ImportProvider>
          <ViewerProvider>
            <Layout />
          </ViewerProvider>
        </ImportProvider>
      </ImageQueryProvider>
    </ToastProvider>
  );
}

function Layout() {
  useLibrarySync();
  useSearchShortcut();
  // The camera asks for the models itself, right where it needs them.
  const live = useSearchParams()[0].get("v") === "live";
  return (
    <div className="flex h-full flex-col">
      <TopBar />
      <main className="flex min-h-0 flex-1 flex-col">
        {!live && <ModelNotice />}
        <div className="min-h-0 flex-1">
          <Outlet />
        </div>
      </main>
      {!isWeb && <Viewer />}
      <DropTarget />
    </div>
  );
}

function TopBar() {
  const { pathname } = useLocation();
  const inLibrary = LIBRARY.some(({ to }) => pathname.startsWith(to));
  const isActive = (to: string) =>
    to === "/" ? pathname === "/" : pathname.startsWith(to) || (to === "/library" && inLibrary);
  return (
    // Leaves the same gap as the scrolling pages do for their scrollbar.
    <header className="shrink-0 overflow-hidden [scrollbar-gutter:stable]">
      <nav
        aria-label="Main"
        className="mx-auto flex h-16 max-w-[96rem] items-center gap-7 px-6 max-sm:gap-5 max-sm:px-4"
      >
        <Link to="/" className="mr-auto font-semibold tracking-tight max-sm:hidden">
          Visual Memory Engine
        </Link>
        {SECTIONS.map(({ to, label }) => (
          <Link
            key={to}
            to={to}
            aria-current={isActive(to) ? "page" : undefined}
            className={`text-sm whitespace-nowrap ${
              isActive(to) ? "font-medium text-ink" : "text-ink-soft hover:text-ink"
            }`}
          >
            {label}
          </Link>
        ))}
        {!isWeb && (
          <Link
            to="/settings"
            aria-label="Settings"
            title="Settings"
            className="text-ink-soft hover:text-ink max-sm:hidden"
          >
            <SettingsIcon size={18} strokeWidth={1.75} />
          </Link>
        )}
        <a
          href="https://github.com/faiz-m-shaikh/visual-memory-engine"
          target="_blank"
          rel="noreferrer"
          className="text-sm text-ink-soft hover:text-ink max-sm:ml-auto"
        >
          GitHub
        </a>
      </nav>
      <Progress />
      {inLibrary && !isWeb && (
        <nav
          aria-label="Library"
          className="mx-auto flex max-w-[96rem] gap-6 overflow-x-auto px-6 pb-2 text-sm"
        >
          {LIBRARY.map(({ to, label }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) =>
                `whitespace-nowrap ${isActive ? "text-ink" : "text-ink-soft hover:text-ink"}`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
      )}
    </header>
  );
}

/** A thin line across the window while something is being copied or analyzed. */
function Progress() {
  const { progress } = useImport();
  const { data, isError } = useActivity();
  if (isError) {
    return (
      <p className="bg-danger px-6 py-1.5 text-sm text-canvas">
        The local server isn&rsquo;t responding.
      </p>
    );
  }
  const queued = data ? queuedCount(data) : 0;
  if (!progress && !queued) return null;
  const total = data ? queued + data.counts.indexed + data.counts.failed : 0;
  const value = progress ? progress.finished / progress.total : (total - queued) / total;
  const label = progress
    ? `Copying ${formatCount(progress.finished)} of ${formatCount(progress.total)}`
    : data?.paused
      ? `Paused, ${formatCount(queued)} left`
      : data?.models_ready
        ? `Looking through ${queued === 1 ? "your recording" : `${formatCount(queued)} recordings`}`
        : `${formatCount(queued)} waiting for the models`;
  return (
    <Link
      to={isWeb ? "/" : "/activity"}
      className="mx-auto block max-w-[96rem] px-6 pb-2 text-sm text-ink-soft"
    >
      <span className="tabular-nums">{label}</span>
      <span className="mt-1.5 block h-px bg-line-strong" role="progressbar" aria-label={label}>
        <span
          className="-mt-px block h-0.5 bg-ink transition-[width]"
          style={{ width: `${Math.max(value * 100, 3)}%` }}
        />
      </span>
    </Link>
  );
}

/** Cmd/Ctrl+K, or "/", jumps to search from anywhere. */
function useSearchShortcut() {
  const navigate = useNavigate();
  useEffect(() => {
    if (isWeb) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const typing =
        event.target instanceof HTMLElement && !!event.target.closest("input, textarea, select");
      const shortcut =
        ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") ||
        (event.key === "/" && !typing);
      if (!shortcut || document.querySelector("dialog[open]")) return;
      event.preventDefault();
      const field = document.querySelector<HTMLInputElement>("#visual-search");
      if (field) field.select();
      else void navigate("/search");
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [navigate]);
}
