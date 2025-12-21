"""Quick look at which frames get sampled from a video.

Usage: python scripts/probe_video.py clip.mp4
"""

import sys
from pathlib import Path

from vme.media.video import read_info, sampling_interval_ms

info = read_info(Path(sys.argv[1]))
print(info)
print("sampling every", sampling_interval_ms(info.duration_ms, 0.5, 400), "ms")
