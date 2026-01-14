import { Link, type RouteObject } from "react-router";
import { isWeb } from "@/api/client";
import { Shell } from "@/components/Shell";
import { EmptyState, Page } from "@/components/Page";
import { ActivityPage } from "@/features/activity/ActivityPage";
import { CollectionPage } from "@/features/collections/CollectionPage";
import { CollectionsPage } from "@/features/collections/CollectionsPage";
import { LibraryOverview } from "@/features/overview/LibraryOverview";
import { ScanPage } from "@/features/scan/ScanPage";
import { InsidePage } from "@/features/inside/InsidePage";
import { DuplicatesPage } from "@/features/library/DuplicatesPage";
import { LibraryPage } from "@/features/library/LibraryPage";
import { ObjectPage } from "@/features/objects/ObjectPage";
import { ObjectsPage } from "@/features/objects/ObjectsPage";
import { SearchPage } from "@/features/search/SearchPage";
import { SettingsPage } from "@/features/settings/SettingsPage";

function Broken() {
  return (
    <EmptyState
      title="Something broke"
      action={
        <a href="." className="underline underline-offset-4">
          Reload
        </a>
      }
    >
      Sorry about that. Your videos are still here.
    </EmptyState>
  );
}

/** Screens that need the Python server. */
const SERVER_ROUTES: RouteObject[] = [
  { path: "media", element: <LibraryPage /> },
  { path: "media/duplicates", element: <DuplicatesPage /> },
  { path: "search", element: <SearchPage /> },
  { path: "objects", element: <ObjectsPage /> },
  { path: "objects/:label", element: <ObjectPage /> },
  { path: "collections", element: <CollectionsPage /> },
  { path: "collections/:id", element: <CollectionPage /> },
  { path: "activity", element: <ActivityPage /> },
  { path: "settings", element: <SettingsPage /> },
];

export const routes: RouteObject[] = [
  {
    element: <Shell />,
    errorElement: <Broken />,
    children: [
      { index: true, element: <ScanPage /> },
      { path: "library", element: <LibraryOverview /> },
      { path: "how", element: <InsidePage /> },
      ...(isWeb ? [] : SERVER_ROUTES),
      {
        path: "*",
        element: (
          <Page title="Not found">
            <EmptyState title="There's nothing at this address">
              <Link to="/" className="underline underline-offset-2">
                Go to the start
              </Link>
            </EmptyState>
          </Page>
        ),
      },
    ],
  },
];
