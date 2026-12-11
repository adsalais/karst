#!/bin/sh
# Makes the README's pictures and animations again, into docs/media:
#   seasons.webp  a year, summer to summer, under a clear sky
#   weather.webp  a winter noon: sunshine, rain, snow, a blizzard, sunshine, thaw
#   day.webp      a summer day, midnight to midnight
#   smiley.jpg    a smiling face dug into the lawn with the digging tool
#   voxels.jpg    the films' view as the voxels it is made of
#   river.jpg     a fall of the river above the lake
# Needs ffmpeg (with libwebp) and a few minutes. Nothing else is touched:
# the face is dug in memory only, not saved to edits.bin.
#
#   tools/readme-media.sh            all of them
#   tools/readme-media.sh day        only that one (seasons, weather, day, stills)
set -e
cd "$(dirname "$0")/.."
OUT=docs/media
TMP=target/readme-media
VIEW=" -39.0,2.4,408.6,5.68,0.12"      # the films' viewpoint: x, metres above the ground, z, turn, tilt
LAWN=" -42,5.5,404,4.9,-1.0"           # looking down at the lawn, for the face
FALL=" -343,3,676,-0.2,0.05"           # up the last fall of the river that runs into the home lake
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libwebp; then
    echo "readme-media: ffmpeg with libwebp is needed (https://ffmpeg.org)" >&2
    exit 1
fi
mkdir -p "$OUT" "$TMP"
cargo build --release
BIN=target/release/voxel_terrain

film() {  # name, pictures, pictures a second, frames rendered for each picture
    rm -rf "$TMP/$1"
    "$BIN" --screenshot "$TMP/last.png" --width 1280 --height 720 --cam "$VIEW" --film "$1" --frames "$2" --sub "$4" --dump "$TMP/$1"
    # (libwebp, every picture whole: libwebp_anim only stores what changed
    # from the picture before, and in a slow change such as the seasons it
    # left squares of an earlier picture standing, green in the autumn grass.)
    ffmpeg -loglevel error -y -framerate "$3" -i "$TMP/$1/f%04d.png" -vf scale=720:405:flags=lanczos \
        -c:v libwebp -q:v 62 -compression_level 4 -loop 0 "$OUT/$1.webp"
    echo "wrote $OUT/$1.webp"
}

still() {  # name, viewpoint, extra options
    name=$1
    view=$2
    shift 2
    "$BIN" --screenshot "$TMP/$name.png" --width 1600 --height 900 --spp 96 --cam "$view" --tod 15.5 --weather 0.1 "$@"
    ffmpeg -loglevel error -y -i "$TMP/$name.png" -q:v 3 "$OUT/$name.jpg"
    echo "wrote $OUT/$name.jpg"
}

want=${1:-all}
# (Many frames to a picture for the day: with few, the moon left two paler moons behind it.)
case $want in all|day) film day 280 20 30 ;; esac
case $want in all|seasons) film seasons 300 20 8 ;; esac
case $want in all|weather) film weather 450 20 8 ;; esac
case $want in all|stills)
    still smiley "$LAWN" --smiley 180
    still voxels "$VIEW" --voxel-view
    still river "$FALL"
    ;;
esac
