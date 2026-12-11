#!/bin/sh
# Runs the world (the main program). Anything after the name is passed on:
#   ./karst.sh --tod 22 --month 0.5
cd "$(dirname "$0")" && exec cargo run --release --bin voxel_terrain -- "$@"
