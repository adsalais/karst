# Working in this repository

- Every feature and every fix goes in its own branch (`feat/...`, `fix/...`,
  `perf/...`, `docs/...`), and is committed there. Do not leave finished work
  uncommitted in the working tree, and do not mix two unrelated changes in
  one branch or one commit.
- Merge to `main` only when asked.
- When testing, always run the program headless: pass `--screenshot FILE`,
  which renders to a picture and exits without opening a window. Never
  start the windowed program to check a change.
- Trees must not have gaps: in the tree generator (`src/trees.rs`) every
  stick starts on the wood it grows from, so that the whole tree holds
  together, through its sticks, to the ones in the ground. A gap leaves a
  bough hanging in the air, and it comes away by itself when the tree is
  cut. Start a stick on the sticks actually drawn (`along_taper`, `onto`),
  not on the curve `taper` follows nor below the end of a leaning stick.
  After any change to how a tree grows, run
  `cargo test --release every_stick_holds_to_the_ground`, and add any new
  species to its list. The rule is set out in full at the top of `trees.rs`.

# Performance: what was tried and dropped

Read this before trying to make loading, streaming, the water or a frame
faster. Each line is an attempt that was measured and then dropped, or
weighed and not made, with the reason. What worked is in the code and its
comments, not here. Do not try these again unless what they depended on has
changed, and add to the list whenever an attempt is dropped.

The numbers are from a Ryzen 7 4800H (8 cores, 15 generation threads) and an
RTX 3060 laptop (6 GB), at the default start, 1280 x 720.

## Measurements that misled

- Two runs of a load compared once: the wait varies by a second with the
  machine's temperature. Alternate the two builds, several runs each. A
  change under 5 % of the work does not show in the wait at all.
- GPU pass times from runs in a fixed order (A B, A B): identical code has
  shown 0.3 ms of difference that way. Use the order A B B A, four runs each
  at least (`--moving 120 --freeze` prints the passes).
- A view that was meant to show the lake and was inside a tree: look at the
  picture before believing a timing made on it.
- Numbers written in a comment before they were measured: only measured
  numbers go in comments and commit messages.

## Loading and streaming (CPU)

For reference: a load is about 190 to 200 s of work on the generation threads
for 14 s of waiting, more than half of it the surface points (the distances
to the shapes, from the GPU shape service). The threads are never idle (0.2 s
in a whole load) and no job is longer than 0.4 s, so the load is bound by the
amount of work, not by a queue or a lock. That is why most of what follows
gave nothing.

Tried, measured, dropped:

- Triangles in vertex-cache order: no gain that could be seen in the mesh
  pass, and it slowed streaming. Taken out again.
- The foliage pass of a chunk limited to the cubes near foliage: exact, but
  it left out only 20 % of the cubes; no gain.
- Jobs ordered by the way the camera is heading: no measurable difference.
- More generation threads than cores, so that some work while others wait for
  the GPU (15, 20, 26, 32 threads): 13.7 to 14.3 s, all the same.
- Larger or differently made batches for the shape service: no gain.
- Two or three threads for the shape service: the same wait with two, worse
  with three (14.8 s). Slowing the service on purpose by 0.5 ms a pass changed
  nothing either: it is not what the load waits for.
- The mesher reusing its scratch buffers from chunk to chunk: no gain.
- The windows of chunks shifted two chunks ahead of the camera rather than
  one: nothing over one. (One chunk ahead worked, 0 % of fine chunks missing
  at a walk, but it draws each ring less far, changed the reference picture,
  and was not wanted.)

Measured and not made:

- Leaving out of the shape service the points with no shape near them: they
  are 15.8 % of the points and the cheapest to answer, 2 to 4 s of work at
  most, and only 131 requests of 14 287 could be left out whole.
- Trees placed once at the coarse levels, and base heights interpolated: part
  by part, neither is a large enough share of a tile to pay.
- A cut tree's world made again while its falling piece is still being
  meshed (the results held back, then shown with the piece's meshes): the
  oak fell 0.78 to 0.82 s after the cut instead of 0.61 s. Both are on the
  same cores, and its meshes came in at 0.66 s instead of 0.35 s.
- A falling tree's wood meshed at 16 cm and only its leaves at 4 cm: of the
  oak's 0.30 s at 4 cm the leaves are 0.21 s and the wood 0.07 s; 0.06 s
  to gain.
- The noises of a height tile a row at a time was made and kept, but note
  what it gave: 7.5 s less work and no shorter wait. Do not expect more from
  the tiles.

Decided against, for the picture:

- A mesher that goes by the voxels alone, without distances: it would take
  away most of the surface points' time and leave 4 cm steps on the ground,
  the trunks and the branches.
- Foliage of the far rings made only when one comes near.
- The rain-cover map (`shelter.rs`) at 16 cm rather than 4 cm: 0.09 s to
  build instead of 0.37 s, but it misses the thin shell of the house roof
  and some 50 columns get the floor below as their cover: rain in the room.
- A falling tree meshed at 16 cm at the finest (`MOVING_FINEST` in
  `fall.rs`) rather than 4 cm: 0.05 s instead of 0.34 s for the oak, but
  its crown falls as green blobs near the camera.
- Chunks of the coarser rings kept in the GPU cache when they leave their
  window: they are cheap to make again; only the finest ring is kept.

## The water (CPU, its own thread)

- The cells in dense arrays, or in the order of their places and gone through
  in that order: tried with the cells sorted, 1.44 to 1.51 ms a tick either
  way. Memory is not what a tick waits for; what is left is its arithmetic.
- The list of awake cells sorted each tick: no gain.

## A frame (GPU)

- The sky's whole powers (`pow(x, 8.0)` and the like) written as
  multiplications: nothing measurable, 0.05 % of the pixels change by one
  level, and it reads worse.
- The snow's open-sky value (under trees) smoothed for each screen pixel
  in the shading pass: 1.0 ms more there on a snowy view under trees, even
  skipped in the open; 0.6 ms over 5 x 5 taps, with grainier edges. It is
  done once per lighting pixel in the denoiser's first pass instead
  (`open_prefilter`, 0.3 ms).
- The sky's per-frame constants worked out on the CPU: not made. The formulas
  would be written twice, or new uniform fields added, for a few operations a
  pixel.
- The other noises that are multiplied by nothing (frost in summer, the
  water's normal under running water, crown and canopy noise in mesh.wgsl):
  not made. The grass border's four noises gave 0.07 ms and these are
  narrower; the crown and canopy ones decide which foliage pixels are
  discarded, where a mistake is a flicker.
