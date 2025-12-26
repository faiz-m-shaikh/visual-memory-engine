"""Run the open-vocabulary detector on one picture and print what it finds.

Usage: python scripts/try_owlv2.py weights.safetensors photo.jpg
"""

import sys
from pathlib import Path

import cv2

from vme.vision.owlv2 import Owlv2Detector

detector = Owlv2Detector(Path(sys.argv[1]), 960, "auto")
image = cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB)
(found,) = detector.detect([image], 0.3)
for one in sorted(found, key=lambda item: item.confidence, reverse=True):
    print(f"{one.confidence:.2f}  {one.label}")
