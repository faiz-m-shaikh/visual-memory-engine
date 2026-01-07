import { type FormEvent, useState } from "react";
import { Button } from "@/components/Button";
import { Dialog } from "@/components/Dialog";
import { fieldClass } from "@/components/fields";

interface NameDialogProps {
  title: string;
  action: string;
  initial?: string;
  error?: string;
  busy: boolean;
  onSubmit: (name: string) => void;
  onClose: () => void;
}

export function NameDialog({
  title,
  action,
  initial = "",
  error,
  busy,
  onSubmit,
  onClose,
}: NameDialogProps) {
  const [name, setName] = useState(initial);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (name.trim()) onSubmit(name.trim());
  };
  return (
    <Dialog title={title} onClose={onClose}>
      <form onSubmit={submit}>
        <label className="block">
          <span className="text-sm font-medium">Name</span>
          <input
            autoFocus
            value={name}
            maxLength={120}
            onChange={(event) => setName(event.target.value)}
            className={`${fieldClass} mt-1.5 w-full`}
          />
        </label>
        {error && (
          <p role="alert" className="mt-2 text-sm text-danger">
            {error}
          </p>
        )}
        <div className="mt-5 flex justify-end gap-2">
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" variant="primary" disabled={!name.trim() || busy}>
            {action}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
