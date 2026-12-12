# Working in this repository

- Every feature and every fix goes in its own branch (`feat/...`, `fix/...`,
  `perf/...`, `docs/...`), and is committed there. Do not leave finished work
  uncommitted in the working tree, and do not mix two unrelated changes in
  one branch or one commit.
- Merge to `main` only when asked.
- When testing, always run the program headless: pass `--screenshot FILE`,
  which renders to a picture and exits without opening a window. Never
  start the windowed program to check a change.
