# Working in this repository

- Every feature and every fix goes in its own branch (`feat/...`, `fix/...`,
  `perf/...`, `docs/...`), and is committed there. Do not leave finished work
  uncommitted in the working tree, and do not mix two unrelated changes in
  one branch or one commit.
- Merge to `main` only when asked.
- When testing, always run the program headless: pass `--screenshot FILE`,
  which renders to a picture and exits without opening a window. Never
  start the windowed program to check a change.

# Performance: what was tried

Read this before trying to make loading, streaming, the water or a frame
faster. Each line is an attempt that was measured, with its result. Do not
try the ones that failed again unless something they depended on has changed.
The numbers are from a Ryzen 7 4800H (8 cores, 15 generation threads) and an
RTX 3060 laptop (6 GB), at the default start, 1280 x 720. Add to this list
whenever an attempt is made, kept or not.

## How to measure

- Loading: `--screenshot F --spp 1 --water 0 --profile-load`. The wait varies
  by a second from run to run with the machine's temperature: compare two
  builds by alternating runs, several each. A change under 5 % of the work
  does not show in the wait.
- A frame: `--screenshot F --moving 120 --freeze --water 0` prints the GPU
  milliseconds of each pass. They vary by 0.3 ms or more: alternate the two
  builds in the order A B B A, four runs each at least. Two runs in a fixed
  order have shown differences between identical code.
- Streaming: `--run M_PER_S --metres M [--back]` says how many fine chunks
  were missing within their reach.
- The same result: compare pictures pixel by pixel, and for generation or the
  water take a fingerprint (a hash of every value) before and after with a
  temporary test. Most changes below were the same to the last bit.
- `perf` is not available on this machine: use temporary timers and counters,
  and take them out afterwards.

## Loading and streaming (CPU)

A load at the start is about 190 to 200 s of work on the generation threads
for 14 s of waiting. Of it: surface points about 110 to 118 s (the distances
to the shapes, asked of the GPU shape service), height tiles 23.5 s, simplify
22 s, the shapes' tree 12 s, mask 5 s, quads 5 s. The threads are never idle
(0.2 s in a whole load) and no job is longer than 0.4 s: the load is bound by
the amount of work, not by a queue or a lock.

Kept:

- A far river's surface worked out once per column, not per chunk: 15.2 ->
  14.4 s of loading.
- New chunks before the ones redone for their grass, and the grass blades a
  mesh of their own: walking through a wood, fine chunks missing within reach
  15 % -> 4 %; running, 87 % -> about 30 %.
- Chunks of the finest ring that leave their window are kept in the GPU pools
  (512 MB): going 80 m and back at a run, 16 % -> 0 % missing on the way back.
  Kept for the finest ring only: the other rings are cheap to make again.
- Crowns stay whole while the fine chunks under them load (a fix for popping,
  not for speed).
- The noises of a height tile filled a row at a time: tiles 31 -> 23.5 s of
  work, the same tiles. It does not show in the wait (see "How to measure").

Tried, no gain, not kept:

- Triangles in vertex-cache order: no gain in the mesh pass that could be
  seen, and it slowed streaming. Taken out again.
- The foliage pass of a chunk limited to the cubes near foliage: exact, but
  it left out only 20 % of the cubes.
- Jobs ordered by the way the camera is heading: no measurable difference.
- More generation threads than cores (15, 20, 26, 32): 13.7 to 14.3 s, all
  the same.
- Two or three threads for the GPU shape service: the same wait with two,
  worse with three (14.8 s). Slowing the service on purpose by 0.5 ms a pass
  changed nothing either: it is not what the load waits for.
- The mesher reusing its scratch buffers from chunk to chunk: no gain.
- The cells of the water in the order of their places, gone through in that
  order (what dense arrays would give): 1.44 to 1.51 ms a tick either way.
  What is left of a tick is its arithmetic.

Measured and not worth doing:

- Leaving out of the shape service the points with no shape near them: they
  are 15.8 % of the points and the cheapest to answer; 2 to 4 s of work at
  most.
- Trees placed at the coarse levels, and base heights interpolated: looked at
  part by part, neither is a large enough share of a tile.

Decided against, for the picture:

- A mesher that goes by the voxels alone (no distances): it would take away
  most of the surface points' time, and leave 4 cm steps on the ground, the
  trunks and the branches.
- Foliage of the far rings made only when one comes near: kept as it is.
- The windows of chunks shifted one chunk ahead of the camera: it worked (0 %
  missing at a walk, 1 to 2 % at a run; two chunks ahead gave nothing over
  one), but it draws each ring less far and was not wanted. Not merged.

Not tried yet: a cache of chunks on disk; the masses of leaves at half
resolution.

## The water (CPU, its own thread)

Kept:

- The two pictures of the drawn volume made and eased only in the rows that
  hold water: a volume 12.7 -> 0.35 ms with no water, 19.4 -> 5.7 ms by the
  brook, ten times a second. The same bytes.
- Each cell keeps the numbers of its six neighbours: a tick 1.9 -> 1.45 ms by
  the brook (14 000 cells). The same to the last bit.

## A frame (GPU)

Kept:

- The running water's boxes cull one face: mesh pass 6.24 -> 4.85 ms standing
  in the brook.
- `detail_read` samples the one texture asked for.
- wgpu's loop counters off (`KARST_LOOPS_BOUNDED=1` puts them back): about
  1.8 ms a frame.
- The grass border's noise only on a border: shade 2.90 -> 2.83 ms.
- Only the rows and slices of the water volume that hold water are uploaded.
- `vnoise3` divides once an axis, not three times: shade 2.91 -> 2.53 ms.
  Integer divisions are dear in a shader: look for others before anything
  else.
- `light_rays` reads the surface `light_find` found, and does not work it out
  again: trace 0.2 to 0.4 ms less.
- A mirrored sky is shaded in `light_store`, not inside the ray loop: trace
  4.29 -> 3.37 ms over a lake under clouds, nothing elsewhere.

The rule behind the last two: in `light_rays` a thread that does anything
dear between two rays keeps the rest of its group waiting. Move such work to
`light_find` or `light_store`, where the threads go together.

Tried, no gain, not kept:

- The sky's whole powers (`pow(x, 8.0)` and the like) as multiplications:
  nothing measurable, and 0.05 % of the pixels change by one level.

Not tried, and why:

- The sky's per-frame constants worked out on the CPU: the formulas would be
  written twice, or new uniform fields added, for a few operations a pixel.
- The other noises that are multiplied by nothing (frost in summer, the
  water's normal under running water, crown and canopy noise in mesh.wgsl):
  the border's four noises gave 0.07 ms and these are narrower; the crown and
  canopy ones decide which foliage pixels are discarded, where a mistake is a
  flicker.
