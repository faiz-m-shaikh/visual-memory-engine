import { useMutation } from "@tanstack/react-query";
import { api } from "@/api/client";
import type { Preferences } from "@/api/types";
import { Button } from "@/components/Button";
import { useErrorToast, useToast } from "@/components/Toast";
import { NumberField, Row, Section, type SettingsSectionProps, Toggle } from "./controls";

export function ProcessingSettings({ preferences, save }: SettingsSectionProps) {
  const { video, detection } = preferences;
  const notify = useToast();
  const onError = useErrorToast();
  const reprocess = useMutation({
    mutationFn: () => api.reprocess(true),
    onSuccess: () => notify("Your library is queued for re-analysis"),
    onError,
  });
  const setVideo = (change: Partial<Preferences["video"]>) =>
    void save({ ...preferences, video: { ...video, ...change } });
  const setDetection = (change: Partial<Preferences["detection"]>) =>
    void save({ ...preferences, detection: { ...detection, ...change } });

  return (
    <Section title="Processing">
      <Row
        label="Sample a video frame every"
        hint="Shorter intervals catch briefer moments but take longer to index."
        htmlFor="interval"
      >
        <NumberField
          id="interval"
          value={video.sample_interval_s}
          min={0.2}
          max={60}
          step={0.1}
          unit="seconds"
          onCommit={(sample_interval_s) => setVideo({ sample_interval_s })}
        />
      </Row>
      <Row
        label="Most frames per video"
        hint="Longer videos are sampled more sparsely to stay within this."
        htmlFor="max-frames"
      >
        <NumberField
          id="max-frames"
          value={video.max_frames}
          min={1}
          max={5000}
          step={50}
          unit="frames"
          onCommit={(max_frames) => setVideo({ max_frames })}
        />
      </Row>
      <Row
        label="Skip unchanged frames"
        hint="Leaves out samples where nothing moved since the previous one."
        htmlFor="skip-static"
      >
        <Toggle
          id="skip-static"
          checked={video.skip_static_frames}
          onChange={(skip_static_frames) => setVideo({ skip_static_frames })}
        />
      </Row>
      <Row
        label="Keep detections above"
        hint="Lower values find more objects, including more mistakes."
        htmlFor="min-confidence"
      >
        <NumberField
          id="min-confidence"
          value={Math.round(detection.min_confidence * 100)}
          min={5}
          max={95}
          step={5}
          unit="%"
          onCommit={(value) => setDetection({ min_confidence: value / 100 })}
        />
      </Row>
      <Row
        label="Embed detected objects"
        hint="Lets searches match a single object in a busy picture. Indexing is faster without it."
        htmlFor="embed-regions"
      >
        <Toggle
          id="embed-regions"
          checked={detection.embed_regions}
          onChange={(embed_regions) => setDetection({ embed_regions })}
        />
      </Row>
      <Row
        label="Apply to existing media"
        hint="These settings affect new imports. Re-analyze to apply them to everything."
      >
        <Button disabled={reprocess.isPending} onClick={() => reprocess.mutate()}>
          Re-analyze library
        </Button>
      </Row>
    </Section>
  );
}
