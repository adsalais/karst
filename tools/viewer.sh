#!/bin/sh
# Runs the viewer of materials and trees. Anything after the name is passed on.
cd "$(dirname "$0")/.." && exec cargo run --release --bin viewer -- "$@"
