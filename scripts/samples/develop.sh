#!/usr/bin/env bash
# Turns rendered frames into the example videos, with the slight grain and darker corners
# of a phone camera.
#
#   scripts/samples/develop.sh <rendered folder>
set -euo pipefail
rendered="$1"
output="$(dirname "$0")/../../frontend/public/assets/samples"
look="vignette=PI/9,noise=alls=4:allf=t"
mkdir -p "$output"

develop() {
  ffmpeg -y -loglevel error -framerate 24 -i "$rendered/$1/%04d.png" -vf "$look" -c:v libx264 \
    -preset slow -crf 21 -pix_fmt yuv420p -movflags +faststart "$output/$2.mp4"
}
develop desk-1 "Desk"
develop desk-2 "Desk, later"
develop living-room "Living room"
develop kitchen "Kitchen"
develop workshop "Workshop"
ffmpeg -y -loglevel error -i "$rendered/hallway/0000.png" -vf "$look" -q:v 2 "$output/Hallway.jpg"
