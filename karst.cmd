@echo off
rem Runs the world (the main program). Anything after the name is passed on.
cd /d "%~dp0"
cargo run --release --bin voxel_terrain -- %*
