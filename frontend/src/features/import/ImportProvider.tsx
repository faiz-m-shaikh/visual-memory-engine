import { useQueryClient } from "@tanstack/react-query";
import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import { useNavigate } from "react-router";
import { api, isWeb } from "@/api/client";
import { keys, refreshLibrary } from "@/api/queries";
import { useToast } from "@/components/Toast";
import { scanUrl } from "@/features/scan/selection";
import { plural } from "@/lib/format";
import { ImportDialog } from "./ImportDialog";

export interface UploadProgress {
  total: number;
  finished: number;
}

interface ImportContextValue {
  progress: UploadProgress | null;
  upload: (files: File[]) => void;
  /** Lets the user pick files, and shows the first one added. */
  choose: () => void;
  openFolderDialog: () => void;
}

const ImportContext = createContext<ImportContextValue | null>(null);

export function useImport(): ImportContextValue {
  const value = useContext(ImportContext);
  if (!value) throw new Error("useImport must be used inside ImportProvider");
  return value;
}

const PARALLEL_UPLOADS = 3;
const ACCEPT = isWeb ? "video/*,image/*" : "video/*,image/*,.heic,.heif,.mkv,.avi";

export function ImportProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const notify = useToast();
  const navigate = useNavigate();
  const input = useRef<HTMLInputElement>(null);
  const [progress, setProgress] = useState<UploadProgress | null>(null);
  const [dialogOpen, setDialogOpen] = useState(false);

  const upload = useCallback(
    (files: File[]) => {
      if (!files.length) return;
      const tally = { imported: 0, duplicate: 0, unchanged: 0 };
      const failures: { name: string; reason: string }[] = [];
      const queue = [...files];
      // Batches can overlap, so progress is adjusted rather than replaced.
      setProgress((current) => ({
        total: (current?.total ?? 0) + files.length,
        finished: current?.finished ?? 0,
      }));

      const work = async () => {
        for (let file = queue.shift(); file; file = queue.shift()) {
          try {
            const { outcome, media_id } = await api.upload(file);
            tally[outcome] += 1;
            if (file === files[0]) {
              refreshLibrary(client);
              void navigate(scanUrl(media_id));
            }
          } catch (error) {
            const reason = error instanceof Error ? error.message : "Unknown error";
            failures.push({ name: file.name, reason });
          }
          setProgress((current) => current && { ...current, finished: current.finished + 1 });
        }
      };

      void Promise.all(Array.from({ length: PARALLEL_UPLOADS }, work)).then(() => {
        setProgress((current) =>
          current && current.finished >= current.total ? null : current,
        );
        void client.invalidateQueries({ queryKey: keys.activity });
        refreshLibrary(client);
        const parts = [];
        if (tally.imported) parts.push(`Added ${plural(tally.imported, "file")}`);
        if (tally.duplicate) parts.push(`${tally.duplicate} already in your library`);
        if (parts.length) notify(parts.join(" · "));
        const [first] = failures;
        if (first) {
          const others = failures.length > 1 ? ` (and ${failures.length - 1} more)` : "";
          notify(`Couldn't add ${first.name}${others}: ${first.reason}`, "error");
        }
      });
    },
    [client, navigate, notify],
  );

  const choose = useCallback(() => input.current?.click(), []);
  const openFolderDialog = useCallback(() => setDialogOpen(true), []);
  const value = useMemo(
    () => ({ progress, upload, choose, openFolderDialog }),
    [progress, upload, choose, openFolderDialog],
  );

  return (
    <ImportContext value={value}>
      {children}
      <input
        ref={input}
        type="file"
        multiple
        aria-label="Videos or photos to add"
        accept={ACCEPT}
        className="hidden"
        onChange={(event) => {
          upload([...(event.target.files ?? [])]);
          event.target.value = "";
        }}
      />
      {dialogOpen && <ImportDialog onClose={() => setDialogOpen(false)} />}
    </ImportContext>
  );
}
