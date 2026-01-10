/** The examples, for adding them to a library on the Python server. */
const SAMPLES = [
  "Workshop.mp4",
  "Kitchen.mp4",
  "Living room.mp4",
  "Desk.mp4",
  "Hallway.jpg",
  "Desk, later.mp4",
];
const HOUR = 3_600_000;

export async function fetchSamples(): Promise<File[]> {
  return Promise.all(
    SAMPLES.map(async (name, index) => {
      const response = await fetch(`/assets/samples/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error("The examples could not be loaded");
      const blob = await response.blob();
      // Their order in time is part of the story.
      const lastModified = Date.now() - (SAMPLES.length - index) * 20 * HOUR;
      const type = name.endsWith("jpg") ? "image/jpeg" : "video/mp4";
      return new File([blob], name, { type, lastModified });
    }),
  );
}
