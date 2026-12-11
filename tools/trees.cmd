@echo off
rem Runs the row of trees. Anything after the name is passed on.
cd /d "%~dp0.."
cargo run --release --bin trees -- %*
