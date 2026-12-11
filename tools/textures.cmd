@echo off
rem Runs the gallery of materials. Anything after the name is passed on.
cd /d "%~dp0.."
cargo run --release --bin textures -- %*
