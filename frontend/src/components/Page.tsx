import type { ReactNode } from "react";
import { Button } from "./Button";

interface PageProps {
  title: ReactNode;
  detail?: ReactNode;
  actions?: ReactNode;
  toolbar?: ReactNode;
  children: ReactNode;
}

/** A screen: fixed header, optional toolbar, scrolling body. */
export function Page({ title, detail, actions, toolbar, children }: PageProps) {
  return (
    <div className="flex h-full min-w-0 flex-col">
      <header className="mx-auto w-full max-w-[96rem] shrink-0 px-6 pt-8">
        <div className="flex min-h-14 flex-wrap items-end gap-x-4 gap-y-2 pb-4">
          <h1 className="headline truncate pb-1 text-4xl">{title}</h1>
          {detail && <p className="truncate pb-1 text-sm text-ink-soft">{detail}</p>}
          <div className="ml-auto flex items-center gap-2">{actions}</div>
        </div>
        {toolbar && <div className="flex flex-wrap items-center gap-2 pb-3">{toolbar}</div>}
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[96rem]">{children}</div>
      </div>
    </div>
  );
}

interface EmptyStateProps {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
}

export function EmptyState({ title, children, action }: EmptyStateProps) {
  return (
    <div className="mx-auto flex max-w-md flex-col items-center px-6 py-24 text-center">
      <h2 className="headline text-2xl">{title}</h2>
      {children && <div className="mt-3 text-ink-soft">{children}</div>}
      {action && <div className="mt-5 flex gap-2">{action}</div>}
    </div>
  );
}

export function LoadError({ error, retry }: { error: Error; retry: () => void }) {
  return (
    <EmptyState title="This couldn't be loaded" action={<Button onClick={retry}>Try again</Button>}>
      {error.message}
    </EmptyState>
  );
}

/** Corner marks of an empty detection box: a frame with nothing found in it. */
export function FrameCorners({ size = 44 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 44 44" aria-hidden className="text-ink-faint">
      <path
        d="M2 12V2h10M32 2h10v10M42 32v10H32M12 42H2V32"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
      />
    </svg>
  );
}

export function SectionHeading({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-baseline justify-between gap-4">
      <h2 className="headline text-xl">{children}</h2>
      {aside && <div className="text-sm text-ink-faint">{aside}</div>}
    </div>
  );
}
