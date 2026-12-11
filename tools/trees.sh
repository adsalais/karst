#!/bin/sh
# Runs the row of trees. Anything after the name is passed on.
cd "$(dirname "$0")/.." && exec cargo run --release --bin trees -- "$@"
