@echo off
rem Runs the viewer of materials and trees. Anything after the name is passed on.
cd /d "%~dp0.."
cargo run --release --bin viewer -- %*
