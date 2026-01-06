import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { useNavigate } from "react-router";
import { api } from "@/api/client";
import { Button } from "@/components/Button";
import { Dialog } from "@/components/Dialog";
import { fieldClass } from "@/components/fields";

/** Adds a whole folder to the library of the Python server, leaving the files in place. */
export function ImportDialog({ onClose }: { onClose: () => void }) {
  const [path, setPath] = useState("");
  const navigate = useNavigate();
  const client = useQueryClient();
  const scan = useMutation({
    mutationFn: api.startScan,
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: ["scans"] });
      onClose();
      void navigate("/activity");
    },
  });
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (path.trim()) scan.mutate(path);
  };
  return (
    <Dialog title="Add a folder" onClose={onClose}>
      <form onSubmit={onSubmit}>
        <label htmlFor="folder-path" className="text-ink-soft">
          Files stay where they are. Add the same folder again to pick up new ones.
        </label>
        <div className="mt-4 flex gap-2">
          <input
            id="folder-path"
            value={path}
            onChange={(event) => setPath(event.target.value)}
            placeholder="~/Pictures/2024"
            autoComplete="off"
            spellCheck={false}
            aria-invalid={scan.isError}
            className={`${fieldClass} min-w-0 flex-1`}
          />
          <Button
            type="submit"
            variant="primary"
            className="h-10"
            disabled={!path.trim() || scan.isPending}
          >
            Add folder
          </Button>
        </div>
        {scan.isError && (
          <p role="alert" className="mt-2 text-sm text-danger">
            {scan.error.message}
          </p>
        )}
      </form>
    </Dialog>
  );
}
