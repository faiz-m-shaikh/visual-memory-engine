import { EmptyState, Page } from "./Page";

/** Stands in for a screen that isn't built yet. */
export function Placeholder({ title }: { title: string }) {
  return (
    <Page title={title}>
      <EmptyState title="Not built yet">This screen is on the way.</EmptyState>
    </Page>
  );
}
