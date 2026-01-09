import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/api/client";
import { keys } from "@/api/queries";
import type { Preferences } from "@/api/types";
import { LoadError, Page } from "@/components/Page";
import { useErrorToast } from "@/components/Toast";
import { Appearance } from "./Appearance";
import { IndexSettings } from "./IndexSettings";
import { ModelSettings } from "./ModelSettings";
import { ProcessingSettings } from "./ProcessingSettings";
import { RankingSettings } from "./RankingSettings";
import { StorageInfo } from "./StorageInfo";

export function SettingsPage() {
  const client = useQueryClient();
  const onError = useErrorToast();
  const { data, error, refetch } = useQuery({
    queryKey: keys.preferences,
    queryFn: api.preferences,
  });

  const save = async (preferences: Preferences) => {
    const previous = data;
    client.setQueryData(keys.preferences, preferences);
    try {
      client.setQueryData(keys.preferences, await api.savePreferences(preferences));
    } catch (failure) {
      client.setQueryData(keys.preferences, previous);
      onError(failure as Error);
    }
    for (const key of [keys.models, keys.system, keys.activity, ["search"], ["duplicates"]]) {
      void client.invalidateQueries({ queryKey: key });
    }
  };

  return (
    <Page title="Settings" detail="Changes are saved as you make them">
      {error && <LoadError error={error} retry={() => void refetch()} />}
      {data && (
        <div className="max-w-3xl px-6 pb-12">
          <ModelSettings preferences={data} save={save} />
          <ProcessingSettings preferences={data} save={save} />
          <RankingSettings preferences={data} save={save} />
          <IndexSettings preferences={data} save={save} />
          <StorageInfo />
          <Appearance />
        </div>
      )}
    </Page>
  );
}
