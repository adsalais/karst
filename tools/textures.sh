#!/bin/sh
# Runs the gallery of materials. Anything after the name is passed on.
cd "$(dirname "$0")/.." && exec cargo run --release --bin textures -- "$@"
