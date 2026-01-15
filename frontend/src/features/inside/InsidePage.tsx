import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { LoadError } from "@/components/Page";
import { percent } from "@/lib/format";
import { Finding } from "./Finding";
import { Following } from "./Following";
import { Naming } from "./Naming";
import { Recognizing } from "./Recognizing";
import { Cite, References } from "./references";
import { type Inside, fetchInside } from "./data";

/** The story, how each part works, the results, and the sources. */
export function InsidePage() {
  const { data, error, refetch } = useQuery({
    queryKey: ["inside"],
    queryFn: fetchInside,
    staleTime: Infinity,
  });
  return (
    <div className="h-full overflow-y-auto">
      <article className="mx-auto max-w-[96rem] px-6 pt-8 pb-28 max-sm:px-4 sm:pt-14">
        <header className="max-w-3xl">
          <h1 className="headline text-4xl sm:text-5xl">How it works</h1>
          <div className="mt-6 flex flex-col gap-4 text-lg leading-relaxed text-ink-soft">
            <p>
              I haven&rsquo;t gotten the chance to take a computer vision class in college, and
              it&rsquo;s something I&rsquo;ve been curious about for a while, so with some free
              time over winter break, I figured the best way to learn it was to build something
              with it.
            </p>
            <p>
              The idea came from having a lot of photos and videos, where finding one specific
              thing in them is a pain unless I happened to name the file well. So I wanted to see
              if I could make something that watches a video, keeps track of every object in it,
              and still knows it&rsquo;s the same object when it shows up in a different video.
            </p>
            <p>
              I didn&rsquo;t train the two neural networks here, since OWLv2 comes from Google and
              the CLIP weights come from LAION, and both are linked in the sources at the bottom.
              What I worked on is everything around them, from scoring and tracking the detections
              to matching objects between videos and getting it all to run in a browser, and you
              can see how each part works below with demos you can play around with.
            </p>
          </div>
        </header>
        {error && <LoadError error={error} retry={() => void refetch()} />}
        {data && (
          <>
            <Chapter
              number={1}
              title="Detection"
              text={
                <>
                  <p>
                    Most object detectors are trained on a fixed list of categories, usually the 80
                    in the COCO dataset
                    <Cite of={["coco"]} />. That list doesn&rsquo;t have things like a film camera or
                    a thermos, so I went with OWLv2
                    <Cite of={["owlv2", "owlvit"]} />, which is open-vocabulary and can look for
                    pretty much anything you can describe in words.
                  </p>
                  <p>
                    Under the hood it&rsquo;s a vision transformer
                    <Cite of={["vit"]} />. A 960 px frame gets split into 3,600 patches, and every
                    patch predicts a box, an objectness score <V>o</V>, and an embedding I can compare
                    to text. I combine the objectness with the best text score <V>w</V> to rank the
                    boxes, then run non-maximum suppression at an IoU of 0.5 to get rid of overlaps.
                  </p>
                  <Formula>
                    confidence = (<V>o</V> · <V>w</V>)<sup>0.325</sup>
                  </Formula>
                  <p>Try dragging the slider to see how the confidence threshold changes things.</p>
                </>
              }
            >
              <Finding data={data} />
            </Chapter>
            <Chapter
              number={2}
              title="Classification"
              text={
                <>
                  <p>
                    To label each box, OWLv2 compares the object inside it to a list of 425 everyday
                    words that I put together, and I also run a crop of the object
                    through CLIP
                    <Cite of={["clip", "openclip", "laion"]} /> and compare it to the same list.
                  </p>
                  <p>
                    The two models were trained differently, so they don&rsquo;t usually get confused
                    by the same objects. Adding their cosine similarities together before the softmax
                    ended up more accurate than using either one by itself.
                  </p>
                  <Formula>
                    <V>p</V>(word) = softmax( 40 · (cos<sub>OWL</sub> + cos<sub>CLIP</sub>) )
                  </Formula>
                  <p>
                    For a video, I average the scores from every frame an object was detected in and
                    give the sharper ones more weight. Click through the objects to compare the two.
                  </p>
                </>
              }
            >
              <Naming data={data} />
            </Chapter>
            <Chapter
              number={3}
              title="Tracking"
              text={
                <>
                  <p>
                    Running both models on every single frame would take forever, so I only run them
                    about three times per second and use Lucas-Kanade optical flow
                    <Cite of={["lk"]} /> to move the boxes along in between. I track a grid of points
                    forward and then backward, and throw out any point that doesn&rsquo;t end up back
                    where it started
                    <Cite of={["fb"]} />.
                  </p>
                  <p>
                    When the next set of detections comes in, I match them to the existing tracks
                    (this is called tracking by detection
                    <Cite of={["sort"]} />
                    ), using how much the boxes overlap and how similar the objects look:
                  </p>
                  <Formula>score = 0.6 · IoU + 0.4 · similarity</Formula>
                  <p>
                    The chart shows how closely the boxes line up with the real objects over a full
                    video, compared to just leaving them where they were.
                  </p>
                </>
              }
            >
              <Following points={data.following} />
            </Chapter>
            <Chapter
              number={4}
              title="Re-identification"
              text={
                <>
                  <p>
                    To remember objects between videos, every view of an object gets turned into a 512-dimensional embedding, and two views of the same
                    object should end up close together. To compare an object from one video with an
                    object from another, I take the best match for each view and average them.
                  </p>
                  <Formula>
                    <V>s</V>(<V>A</V>, <V>B</V>) = mean<sub>a ∈ A</sub> max<sub>b ∈ B</sub> cos(<V>a</V>
                    , <V>b</V>)
                  </Formula>
                  <p>
                    If the score is at least 0.86 and the predicted labels are compatible, it&rsquo;s
                    counted as the same object. In the grid, the rows are objects from the first desk
                    video and the columns are objects from the videos after it.
                  </p>
                </>
              }
            >
              <Recognizing data={data.recognizing} />
            </Chapter>
            <Chapter
              number={5}
              title="Running it in the browser"
              text={
                <>
                  <p>
                    The website runs both models in the browser using WebGPU and ONNX
                    Runtime
                    <Cite of={["ort"]} />, with no backend behind it.
                  </p>
                  <p>
                    I want to be careful with people&rsquo;s data, so the videos and photos you add
                    are processed in your browser and aren&rsquo;t sent anywhere. They stay saved in
                    that browser until you delete them or use Reset to samples in the Library, so
                    it&rsquo;s worth doing that on a shared computer.
                  </p>
                  <p>
                    The hard part was size, since the original models are about 1.2 GB. I dropped the
                    text encoders (the word list never changes, so I could compute those embeddings
                    ahead of time), then stored the weights as 8-bit integers that get converted back
                    to 16-bit floats once when the page loads them. The table has the options I timed
                    for the detector.
                  </p>
                </>
              }
            >
              <Table
                caption="Detector on one 640 px frame, Chrome on an M1 MacBook"
                head={["", "Size", "Time per frame"]}
                rows={[
                  ["4-bit quantized operators", "64 MB", "0.84 s"],
                  ["8-bit quantized operators", "100 MB", "2.9 s"],
                  ["16-bit floats", "180 MB", "0.46 s"],
                  ["8-bit weights, 16-bit math (what I used)", "91 MB", "0.46 s"],
                ]}
              />
            </Chapter>
            <Results data={data} />
            <Closing />
          </>
        )}
      </article>
    </div>
  );
}

function Chapter({
  number,
  title,
  text,
  children,
}: {
  number: number;
  title: string;
  text: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="mt-20 grid gap-x-16 gap-y-8 border-t border-line pt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]">
      <div>
        <h2 className="headline text-2xl">
          <span className="mr-3 text-ink-faint tabular-nums">{number}</span>
          {title}
        </h2>
        <div className="mt-4 flex max-w-lg flex-col gap-3.5 leading-relaxed text-ink-soft">
          {text}
        </div>
      </div>
      <div className="min-w-0">{children}</div>
    </section>
  );
}

/** A variable. */
const V = ({ children }: { children: ReactNode }) => (
  <var className="font-serif text-ink">{children}</var>
);

const Formula = ({ children }: { children: ReactNode }) => (
  <p className="overflow-x-auto rounded-md bg-panel px-4 py-3 whitespace-nowrap text-ink">{children}</p>
);

function Closing() {
  return (
    <>
      <section className="mt-20 grid gap-x-16 gap-y-8 border-t border-line pt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]">
        <h2 className="headline text-2xl">Where this could go</h2>
        <div className="flex max-w-2xl flex-col gap-4 leading-relaxed text-ink-soft">
          <p>
            The thing I keep thinking about is AR glasses. The live camera on this site already does
            the basic loop they&rsquo;d need: take in a video feed, keep track of what&rsquo;s in
            view, and know which things it has seen before. With glasses you wouldn&rsquo;t have to
            film anything on purpose, because the feed is just whatever you&rsquo;re looking at. You
            could ask where you left your keys and get pointed to the spot where you last saw them.
          </p>
          <p>
            There&rsquo;s a lot to figure out before that could work, like getting the models small
            enough to run on something you wear all day and saving where things are in a room instead
            of in a video frame. It would also need to be private, which matters a lot for something that sees everything you do.
          </p>
        </div>
      </section>
      <section className="mt-20 grid gap-x-16 gap-y-8 border-t border-line pt-8 lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]">
        <div>
          <h2 className="headline text-2xl">Sources</h2>
          <p className="mt-4 max-w-lg leading-relaxed text-ink-soft">
            These are the papers, models and tools this project is built on. OWLv2 is released by
            Google under Apache 2.0, and the CLIP weights by LAION under MIT. The sample videos
            are 3D scenes rendered in Blender using free models
            from Poly Haven, which are public domain (CC0). You can also read the full{" "}
            <a
              href={`${import.meta.env.BASE_URL}licenses.txt`}
              target="_blank"
              rel="noreferrer"
              className="text-ink underline underline-offset-4"
            >
              license texts
            </a>
            .
          </p>
        </div>
        <References />
      </section>
    </>
  );
}

function Results({ data }: { data: Inside }) {
  const { detection, naming, recognition, tracking, pictures } = data.results;
  const [server] = Object.values(detection);
  return (
    <section className="mt-20 border-t border-line pt-8">
      <h2 className="headline text-2xl">Results</h2>
      <div className="mt-4 flex max-w-3xl flex-col gap-3.5 leading-relaxed text-ink-soft">
        <p>
          To get actual numbers, I used a set of 40 rendered scenes with 30 household objects placed
          randomly under different lighting. Since they&rsquo;re rendered, the exact position of
          every object is known, so nothing had to be labeled by hand. I tuned on half of the scenes
          and objects, and these numbers are from the half I held out ({pictures} scenes,{" "}
          {server?.objects} objects). I added YOLOX
          <Cite of={["yolox"]} /> as a baseline to see how a regular 80-category detector does on the
          same scenes.
        </p>
        <p>
          The videos on this site are just samples so there&rsquo;s something to look at right away.
          While building it I also tested it on videos from my own phone, and tested the photo search
          on 1,200 images from COCO.
        </p>
        <p>
          I edited the labels on the samples by hand to be more specific, fixed a few, and removed
          some extra detections, so your own videos will look a bit rougher. Clicking an object shows
          the detector&rsquo;s original label, and the numbers below all use the unedited output.
        </p>
      </div>
      <div className="mt-8 grid gap-x-16 gap-y-12 lg:grid-cols-2">
        <Table
          caption="Detection and labeling"
          head={["", "Recall", "Precision", "Label accuracy"]}
          rows={Object.entries(detection).map(([name, one]) => [
            name,
            percent(one.recall),
            percent(one.precision),
            percent(one.named),
          ])}
        />
        <Table
          caption="Labeling accuracy by model"
          head={["", "Top-1", "Top-3"]}
          rows={Object.entries(naming).map(([name, one]) => [
            name,
            percent(one.first),
            percent(one.top3),
          ])}
        />
        <Table
          caption="Tracking, over every frame of the sample videos"
          head={["", "Mean IoU", "IoU over 0.75"]}
          rows={Object.entries(tracking.overlap).map(([name, value]) => [
            name,
            percent(value),
            percent(tracking.good[name] ?? 0),
          ])}
        />
        <Table
          caption={`Re-identification, ${(recognition.pairs.same + recognition.pairs.different).toLocaleString()} pairs of views`}
          head={["", "Recall", "Precision"]}
          rows={Object.entries(recognition.signals).map(([name, one]) => [
            `${name} embedding`,
            percent(one.same_linked),
            percent(one.links_right),
          ])}
        />
      </div>
    </section>
  );
}

function Table({ caption, head, rows }: { caption: string; head: string[]; rows: string[][] }) {
  return (
    <table className="w-full self-start text-left text-sm">
      <caption className="pb-3 text-left text-base font-medium">{caption}</caption>
      {head.some(Boolean) && (
        <thead>
          <tr className="border-b border-line-strong text-ink-soft">
            {head.map((cell, index) => (
              <th
                key={cell || index}
                scope="col"
                className={`py-2 font-normal ${index ? "pl-4 text-right" : ""}`}
              >
                {cell}
              </th>
            ))}
          </tr>
        </thead>
      )}
      <tbody>
        {rows.map(([name, ...cells]) => (
          <tr key={name} className="border-b border-line">
            <th scope="row" className="py-2.5 font-normal">
              {name}
            </th>
            {cells.map((cell, index) => (
              <td key={index} className="py-2.5 pl-4 text-right tabular-nums">
                {cell}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
