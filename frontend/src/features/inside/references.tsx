interface Reference {
  key: string;
  authors: string;
  title: string;
  where: string;
  url: string;
}

/** Everything the project builds on, in the order the page mentions it. */
const REFERENCES: Reference[] = [
  {
    key: "owlv2",
    authors: "M. Minderer, A. Gritsenko, N. Houlsby",
    title: "Scaling Open-Vocabulary Object Detection",
    where: "NeurIPS 2023",
    url: "https://arxiv.org/abs/2306.09683",
  },
  {
    key: "owlvit",
    authors: "M. Minderer, A. Gritsenko, A. Stone, M. Neumann, et al.",
    title: "Simple Open-Vocabulary Object Detection with Vision Transformers",
    where: "ECCV 2022",
    url: "https://arxiv.org/abs/2205.06230",
  },
  {
    key: "vit",
    authors: "A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, et al.",
    title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    where: "ICLR 2021",
    url: "https://arxiv.org/abs/2010.11929",
  },
  {
    key: "yolox",
    authors: "Z. Ge, S. Liu, F. Wang, Z. Li, J. Sun",
    title: "YOLOX: Exceeding YOLO Series in 2021",
    where: "arXiv 2021",
    url: "https://arxiv.org/abs/2107.08430",
  },
  {
    key: "coco",
    authors: "T.-Y. Lin, M. Maire, S. Belongie, L. Bourdev, et al.",
    title: "Microsoft COCO: Common Objects in Context",
    where: "ECCV 2014",
    url: "https://arxiv.org/abs/1405.0312",
  },
  {
    key: "clip",
    authors: "A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, et al.",
    title: "Learning Transferable Visual Models From Natural Language Supervision",
    where: "ICML 2021",
    url: "https://arxiv.org/abs/2103.00020",
  },
  {
    key: "openclip",
    authors: "M. Cherti, R. Beaumont, R. Wightman, M. Wortsman, et al.",
    title: "Reproducible Scaling Laws for Contrastive Language-Image Learning",
    where: "CVPR 2023",
    url: "https://arxiv.org/abs/2212.07143",
  },
  {
    key: "laion",
    authors: "C. Schuhmann, R. Beaumont, R. Vencu, C. Gordon, et al.",
    title: "LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text Models",
    where: "NeurIPS 2022",
    url: "https://arxiv.org/abs/2210.08402",
  },
  {
    key: "sort",
    authors: "A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft",
    title: "Simple Online and Realtime Tracking",
    where: "ICIP 2016",
    url: "https://arxiv.org/abs/1602.00763",
  },
  {
    key: "lk",
    authors: "B. D. Lucas, T. Kanade",
    title: "An Iterative Image Registration Technique with an Application to Stereo Vision",
    where: "IJCAI 1981",
    url: "https://www.ijcai.org/Proceedings/81-2/Papers/017.pdf",
  },
  {
    key: "fb",
    authors: "Z. Kalal, K. Mikolajczyk, J. Matas",
    title: "Forward-Backward Error: Automatic Detection of Tracking Failures",
    where: "ICPR 2010",
    url: "https://doi.org/10.1109/ICPR.2010.675",
  },
  {
    key: "ort",
    authors: "ONNX Runtime developers",
    title: "ONNX Runtime",
    where: "software, MIT license",
    url: "https://onnxruntime.ai",
  },
  {
    key: "polyhaven",
    authors: "Poly Haven",
    title: "3D models, textures and lighting used in the sample videos",
    where: "CC0 (public domain)",
    url: "https://polyhaven.com",
  },
  {
    key: "blender",
    authors: "Blender Foundation",
    title: "Blender and its Cycles renderer",
    where: "software",
    url: "https://www.blender.org",
  },
];

const idOf = (key: string) => `source-${key}`;

/** Numbered links to the sources below. They scroll, since the address holds the page. */
export function Cite({ of }: { of: string[] }) {
  return (
    <sup className="ml-0.5 text-[0.7em] whitespace-nowrap">
      [
      {of.map((key, index) => {
        const number = REFERENCES.findIndex((one) => one.key === key) + 1;
        return (
          <span key={key}>
            {index > 0 && ", "}
            <button
              type="button"
              aria-label={`Source ${number}`}
              onClick={() =>
                document.getElementById(idOf(key))?.scrollIntoView({ behavior: "smooth", block: "center" })
              }
              className="hover:underline"
            >
              {number}
            </button>
          </span>
        );
      })}
      ]
    </sup>
  );
}

export function References() {
  return (
    <ol className="flex flex-col gap-3.5 text-sm">
      {REFERENCES.map(({ key, authors, title, where, url }, index) => (
        <li key={key} id={idOf(key)} className="flex gap-4">
          <span className="w-5 shrink-0 text-right text-ink-faint tabular-nums">{index + 1}</span>
          <span className="text-ink-soft">
            {authors}.{" "}
            <a
              href={url}
              target="_blank"
              rel="noreferrer"
              className="text-ink underline decoration-line-strong underline-offset-4 hover:decoration-ink"
            >
              {title}
            </a>
            . {where}.
          </span>
        </li>
      ))}
    </ol>
  );
}
