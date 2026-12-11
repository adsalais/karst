# Destructible voxel terrain: smooth mesh, voxel-traced lighting

Rust + wgpu (Vulkan / Metal / DX12). Infinite procedural terrain with caves,
forests, boulders and a stone house, all fully destructible and buildable.

You start on a slope above a lake, facing the house. Walk in through the
door: the room is lit only by sunlight through the windows. Walk down to the
shore to see the water. Everything, including the walls and the trees, can
be dug away.

- **Geometry:** the voxels (4 cm cells near the camera) are turned into a
  smooth triangle mesh and rasterized. Built brick blocks keep flat faces and
  sharp edges.
- **Lighting:** every pixel is lit by rays traced through the voxel trees:
  sun shadows, bounce light, sky light.
- **Saves:** only player edits (18 bytes each).

## Run

```
cargo run --release                 # hybrid: smooth mesh + voxel lighting
cargo run --release -- --voxels     # the earlier demo: 1 cm voxels, ray traced only
cargo run --release --bin textures  # a gallery of the materials, in a small window
cargo run --release --bin trees     # a row of trees: every species at a few ages
cargo test --release
```

| Input | Action |
|---|---|
| Click in the window, or Tab | turn mouse look on (the first click does not edit) |
| Esc, or Tab again | release the mouse |
| WASD | walk. Space jumps, Shift runs. You are blocked by walls and trees and can swim |
| F | switch between walking and flying (flying: Space / C up / down, Shift 10x, Ctrl 100x) |
| Left click | dig a smooth sphere |
| Right click | build a brick block (sharp edges) on the surface |
| Mouse wheel | brush size (3 cm – 4 m) |
| K | run the day and night cycle (a day takes 8 minutes) |
| H / J | one hour forward / back |
| M / L | one month forward / back: the seasons (the world follows over a few seconds) |
| O / P | weather: clearer / worse (0 clear sky to 1 thunderstorm, a tenth a press) |
| U / I | temperature: 2 degrees colder / warmer |
| Y | hand the weather back to itself |
| Tab, then drag | with the mouse free, four sliders at the bottom set the time of day (by minutes), the date (by days), the weather and the temperature |
| Arrow keys | place the sun by hand |
| G | wind on / off (off to start with: with few leaves on the trees it reads as flicker) |
| T | pause time (water, clouds, wind). Paused and standing still, the image refines into a clean still |
| F1 | readout: frame time, GPU time per pass, triangles drawn, GPU memory |
| F3 / F4 / F6 | switch parallax grass / contact shadows / glossy reflections, to see their cost |
| F7 | lighting at half resolution (default) or full |
| F11 | temporal anti-aliasing on (default) / off (then FXAA is used) |
| F12 | automatic exposure on (default) / off |
| X | fine detail textures on (default) / off |
| Z | sharpening on (default) / off |
| V | switch between the smooth view and the pure voxel view of the same world |
| N | denoiser on / off |
| B | bounces 0–3 (0 = direct light only) |
| F5 / F9 | save / load edits (`edits.bin`) |

| Option | Meaning |
|---|---|
| `--base 0\|1\|2` | finest cell: 1, 4 or 16 cm. Default 1 (4 cm) |
| `--ring 16\|32\|64` | ring width in chunks. Default 32: 4 cm detail to 33 m. 16 is lighter (detail to 12 m, a quarter of the memory and load time) |
| `--rings N` | number of rings, each 4x coarser. Default 5 (about 10 km view) |
| `--cam x,y,z,yaw,pitch` | start position in metres; `y` is height above the ground there |
| `--sun azimuth,elevation` | radians |
| `--tod H` | time of day in hours (22 = night) |
| `--weather W` | hold the weather at W: 0 clear, 0.3 fair-weather clouds, 0.55 grey, 0.8 rain, 1 thunderstorm. Without it the sky changes by itself (pictures: 0.15) |
| `--temp C` | temperature at the lake, in degrees |
| `--flash`, `--mist M`, `--fog F`, `--rays R`, `--ui` | pictures only: a stroke of lightning; mist, fog, sun rays held at 0 to 1; the clock and sliders drawn |
| `--fly-mode` | start flying instead of walking |

Headless render:

```
cargo run --release -- --screenshot out.png --width 1280 --height 720 --spp 24 \
    --cam " -65,1.0,-300,0.785,-0.95" --dig 2 --radius 40 --build
```

## What the generator places

All of it is made of the same voxels as the ground, from pure functions of
position, so every chunk and every detail level agrees and nothing is stored.

- **Rough terrain:** hills, ridged mountains, rocky outcrops a few metres
  high, bumps down to 24 cm. Steep ground turns to bare rock.
- **Boulders:** half-buried lumpy stones from 15 cm to 1.6 m, denser on rocky ground,
  and pebbles along the shore.
- **Lakes:** valleys below the water line fill with water, with sandy shores.
- **Trees:** broadleaf (trunk + lumpy crowns of nine blobs) and conifers (trunk + five
  tiers, more of them higher up), following a forest-density map. Beyond
  about 330 m individual trees are replaced by a darker forest floor.
- **The house:** on ground levelled for it;  plinth, plank floor, stone walls with a door and five
  windows, gables, a hollow pitched roof, and a chimney. Walls and floor use
  the sharp-edge mesher; the roof slope is smooth.

Trees, boulders and the house are lists of simple shapes (ellipsoid, box,
cylinder, cone, roof prism) applied before player edits, with the same code
path as digging and building.

## New in this version

- **Detail levels hand over farther away, and fade.** Rings are 32 chunks wide by
  default (was 16), so 4 cm detail is guaranteed to 33 m (was about 10 m), 16 cm to
  133 m, 64 cm to 530 m. Each ring now hands over to the next at a fixed distance
  from the camera instead of at the edge of its loaded window, which moved in 10 m
  jumps. Over the last fifth of that distance both levels are drawn and each pixel
  picks one by a fine fixed pattern whose mix shifts with distance, so one level
  dissolves into the next.
- **Grass blades only near the camera.** Only the columns within about 10 m carry
  real blades (they have zero height beyond that anyway), which is what makes the
  wider rings affordable.

- **Half-resolution lighting (default).** Rays are traced for one in four
  pixels; each lighting pixel samples a different one of its four screen
  pixels every frame, and the result is blended back per screen pixel using
  only lighting pixels on the same surface. Sun shading, highlights and
  textures are still computed at full resolution. Measured here: the
  lighting pass went from 6.1 s to 1.6 s per 1280x720 frame (software).
  F7 switches back to full resolution.
- **Smooth glow.** The glow around bright light is now a proper blur
  (quarter resolution, bell-shaped kernel, two passes) instead of a few
  visible copies of the light.
- **Steady water reflections.** The mirror image is reused across frames (like the rest
  of the lighting) and traced against finer geometry, so it no longer flickers or looks blocky.
- **Calmer grass.** Blades lean together in one slow wave instead of each moving on its own,
  disappear before they get thinner than a pixel, and share lighting with the ground under them.
- **Even grass.** A chunk with more grass than its blade budget now gets
  evenly thinner cover; before, it ran out part-way and left bare strips.

- **Mesh simplification.** Vertices in the same 2x2x2 or 4x4x4 block are merged
  when they share a material and lie on one plane to within 0.3 of a cell.
  Chunk borders are left alone, so chunks still join exactly. Resident
  triangles fell from 34 M to 14 M even after adding the grass below.
- **Real grass and leaves near the camera.** In the finest ring, thin
  triangles are scattered over grass and crown surfaces (about one blade per
  4.6 cm2). They are part of the chunk mesh, so digging removes them. Blades
  shrink into the ground with distance, where the parallax grass takes over.
- **Trees with structure.** A two-part trunk with a slight lean and four
  boughs forking outward, with a leaf cluster at each tip.
- **Walking.** Gravity, collision, stepping up to 44 cm, jumping and swimming,
  tested against the same voxels that are drawn (`src/walk.rs`).
- **Day and night.** The moon takes over when the sun sets, with stars. A lamp
  in the house is a real light: every lit point traces a shadow ray to it, so
  the room glows at night and light spills out through the door and windows.
- **Glossy reflections.** Wet ground by the water and the plank floor
  mirror their surroundings with one traced ray.
- **Readout (F1)** with GPU time per pass, and switches for the costly features.

## Rendering techniques

**Ground cover**
- *Grass with depth.* Near the camera, the grass surface is treated as the
  top of a 7 cm layer of procedural blades. Each pixel's view ray is marched
  down through that layer until it meets a blade or the soil, so blades
  overlap, have dark gaps and bright tips, and shift correctly as you move
  (a 3D form of parallax mapping). It costs no geometry. The wind bends the
  tips, and gusts cross the meadow as lighter bands.
- *Soft material borders.* Grass blends into soil, sand and rock across
  triangles with a noisy edge instead of following the mesh.
- *Forest floor.* Fallen leaves and bare soil under the trees.

**Foliage**
- *Cut-out crowns.* Gaps are cut out of the solid crown per pixel, more
  toward its outline, so it reads as leaves and you see through to the inside.
- *Leaf clusters.* Each 8 cm patch has its own tilt and shade, so a crown is
  made of many small facets.
- *Light through leaves.* On a crown's shaded side, a ray checks whether the
  crown itself is in the sun; if so the leaves glow yellow-green from behind.
- *Sun through foliage.* A sun ray is not stopped by a mass of leaves: it
  loses part of its light in each of the first two 70 cm of foliage, and
  half of what is left filters further down. But only if the sun reaches
  the tree at all: the ray then looks on, up to `FOLIAGE_LOOKS` (4) times
  from `FOLIAGE_SKIP` (4 m) beyond the foliage it met, and gets nothing if
  it meets something solid, such as the hill the sun is behind. Each further
  stretch of foliage on the way lets `FOLIAGE_DEEPER` (0.25) of the light
  through, so a dense wood is dark without being black. Raise it for
  brighter woods (1 = foliage beyond costs nothing), lower it for darker
  ones (0 = it blocks like a wall). All three are constants in
  `shaders/light_pass.wgsl`.
- Crowns sway in the wind.

**Rock**
- Creased relief (sharp ridges), layered colour bands, a few thin cracks,
  lichen patches. Outcrops are stepped into ledges; boulders are lumpy.

**Materials (physically based)**
- *Normal mapping:* the surface normal is tilted by the slope of a two-scale
  noise field, different for each material.
- *Specular highlights:* a GGX microfacet highlight from the sun, with a
  roughness per material. Sand and snow grains sparkle.
- *Fresnel sky sheen* at grazing angles.
- *Wet shoreline:* ground just above the water is darker and glossy.
- Masonry, plank and roof-tile patterns drawn from the exact world position.

**Light**
- *Sun and bounce light are kept apart.* The denoiser cleans "is the sun
  visible" and "how much bounce light arrives"; the sun's effect is then
  computed per pixel with the detailed normal, so relief and shadow edges stay crisp.
- *Sun shafts.* One shadow ray from a random point along each camera ray
  finds which parts of the mist are sunlit; gaps between trees and window openings show as shafts
  of light. Reused across frames like the rest of the lighting.
- *Cloud shadows.* The cloud layer is one function of world position: the sky
  shows it from below and the ground receives its shadow, so they match and
  drift together.
- *Contact shadows.* A screen-space pass darkens the last few centimetres
  where surfaces meet, which the voxel rays are too coarse to resolve.
- Soft sun shadows and multi-bounce light from the voxel trees.

**Water**
- See-through with depth tint, a mirror ray traced through the voxels,
  Fresnel, moving ripples, and light patterns (caustics) playing on the lake bed.

**Atmosphere and display**
- Sky with horizon haze, sun glow and drifting clouds; ground mist and
  height fog.
- Bloom (glow around very bright light), filmic tonemap, temporal anti-aliasing, vignette, dithering.

## The hybrid renderer

Each frame:

1. **G-buffer** (`shaders/mesh.wgsl`): the visible chunk meshes are rasterized into
   position, normal and material textures. Reversed infinite depth keeps
   precision from 5 cm to the horizon.
2. **Lighting** (`shaders/light_pass.wgsl`, entries `light_find`, `light_rays`,
   `light_store`): one sample per pixel of sun
   visibility and bounce light, traced through the voxel rings; plus one
   mirror ray for water pixels.
3. **Denoising** (`shaders/denoise.wgsl`): see below.
4. **Composite** (`shaders/composite.wgsl`): full-resolution shading, water, fog.
5. **Display** (`shaders/blit.wgsl`): tonemap, FXAA.

**Denoiser.** One sample per pixel is very grainy, so the lighting is cleaned
up in three steps:
- *Light without colour.* Rays compute the light arriving at a surface, not
  its final colour. Light varies smoothly, so it can be blurred and reused
  without smearing the surface texture, which is applied at the end.
- *Reuse across frames.* For each pixel, the shader works out where that
  surface point was on screen in the previous frame and blends with the light
  stored there, if it really is the same surface (same plane, same facing).
  History is capped at about 32 frames while moving, cut to 6 right after the
  sun or the scene changes, and unlimited when everything is still.
- *Edge-aware blur* (4 passes, taps 1, 2, 4, 8 pixels apart). It never crosses
  to a different surface, and its strength falls as a pixel gains history, so
  newly revealed areas are smoothed while settled areas stay sharp.
When nothing moves, finished frames are also averaged for a clean still.

**Meshing** (`chunk.rs`, surface nets):
- Each cell has a "how solid" value from the generator (height, cave fields) and
  the edits. One vertex is placed per grid cube the surface passes through, at
  the average of the surface crossings, so the mesh is smooth, not stepped.
- Vertices touching a built brick cell stay on the grid instead, so blocks are
  exactly flat with sharp edges. Their normals are per face.
- Neighbouring chunks compute identical border vertices, so they join without gaps.
- Where a fine ring meets a coarser one, short strips reaching into the ground
  ("skirts") cover the small mismatch.

**Which mesh is drawn where:** a coarse chunk is replaced by its 64 finer
chunks only once all of them have loaded, so loading never shows a hole.
Chunks outside the view are skipped.

**Voxel lighting under a smooth surface:** the voxel version of a slope is a
staircase. Lighting rays start slightly above the mesh and ignore voxels
until they are about 1.6 cells above the surface plane, so the staircase does
not shadow the smooth surface it belongs to.

## World structure

```
                 ring 0: 4 cm cells, 41 m wide      ┐ each ring: 16^3 chunk slots (toroidal)
                 ring 1: 16 cm,      164 m          │ each chunk: 64^3 cells, stored as
camera  ───►     ring 2: 64 cm,      655 m          │   - a sparse 64-tree (lighting rays)
                 ring 3: 2.6 m,      2.6 km         │   - a smooth mesh (drawing)
                 ring 4: 10 m,       10 km          ┘ in GPU pools, patched per chunk
```

| File | What it does |
|---|---|
| `src/terrain.rs` | Generator in integer centimetres: height (hills, ridged mountains, bumps, cm-scale relief), surface kinds (grass, bare dirt, sand, snow, rock on steep slopes), grass tufts and flowers, cave fields, materials |
| `src/chunk.rs` | One chunk: occupancy bit-columns → caves → edits → 64-tree and smooth mesh. Also picking |
| `src/edits.rs` | The player's edits: ordered log with a spatial index; swallowed edits are dropped |
| `src/stream.rs` | Rings, worker threads, priorities, GPU pool allocators, per-frame draw list |
| `src/walk.rs` | Walking: gravity and collision against the voxels |
| `src/shaders/common.wgsl` | Put in front of every shader: frame parameters, and the wind formulas the mesh and lighting shaders must agree on |
| `src/shaders/mesh.wgsl` | Mesh → G-buffer |
| `src/shaders/lighting_core.wgsl` | Ring / chunk-grid / 64-tree traversal |
| `src/shaders/materials.wgsl` | Colours, sky and clouds, surface detail |
| `src/shaders/light_pass.wgsl`, `denoise.wgsl`, `composite.wgsl`, `bloom.wgsl` | The lighting passes, in the order they run |
| `src/gpu.rs`, `src/shaders/blit.wgsl`, `src/main.rs` | wgpu plumbing, display, window and input |
| `tests/render.rs`, `tests/ref/` | Picture tests and their stored pictures |

### Optimisations carried over from the voxel version

**Precision and memory**
- Camera-centred rings: the shader only sees coordinates in 0..2048 per ring, so
  1 cm is exact anywhere in the world. Memory depends on view distance only.
- Noise is evaluated on integer lattices from integer cm coordinates: no drift far from the origin.
- Only voxels with an air neighbour are stored; hidden ones are regenerated when exposed.

**Tracing**
- Three levels of empty-space skipping: a bit per 4x4x4 chunks (256 cells), the chunk grid (64), then the tree (16 / 4 / 1).
- Bounce and shadow rays stop at coarse tree nodes with distance, and continue into coarser rings.
- While a chunk is still loading, rays use the next coarser ring there instead of showing a hole.

**Generation** (CPU worker threads, nearest and coarsest first)
- Occupancy is one `u128` per column: filling, carving, edits and the hidden-voxel test are bit operations.
- One height tile per chunk column, shared by the whole vertical stack; chunks fully above or below the surface cost nothing.
- Large-scale height is evaluated on a 16 cm lattice and interpolated; only cm-scale relief is per voxel.
- Caves: a proven bound on the noise gradient rejects most underground chunks with one sample;
  the rest evaluate the field on an 8–16 cm lattice and skip lattice cells that are all rock.
- Rings beyond ~160 m only carve caves near the surface (entrances).
- Materials are computed only for stored (visible) voxels.

**Editing and upload**
- Edits are an operation log applied as vertical spans per column, at every LOD, so craters show from far away.
- A finished chunk is written into a free range of the GPU pools (a few KB); nothing else is re-uploaded.
- Pools grow on demand up to the GPU's buffer limit.

## Measured (2-core cloud VM, CPU-only software Vulkan)

Hybrid defaults (5 rings of 16^3 chunks, 4 cm cells):

- Default (`--ring 32`): load about 79 s on 2 cores, 12,500 chunks, 48 M triangles resident,
  790 MB on the GPU; the start view draws about 2,300 chunk meshes, 9.7 M triangles.
- `--ring 16`: load about 19 s, 2,900 chunks, 12.5 M triangles, 220 MB; draws about 400 chunk
  meshes, 2.3 M triangles.
- Per frame at 1280x720 on this CPU-only machine: mesh pass 0.2 s, lighting 1.6 s (6.1 s at
  full resolution), display 0.03 s. On a real GPU the first report was 32-39 ms of lighting
  at full resolution.
- Dig or build: all rings rebuilt (trees and meshes) in 24–31 ms; picking 4–9 ms.
- Flying 100 m: 4 s of generation, memory stays flat.
- Frame rate was not measurable here (no GPU).

The `--voxels` mode measures as before: 132 MB and about 30 s to load at `--ring 32`.

## Known limits / next steps

1. **The lighting pass is still the largest cost.** Use F1 and the feature switches to see
   what your GPU can afford. With half-resolution lighting, thin things (grass blades, leaf
   edges) take a few frames to settle after fast motion.
2. **Denoiser trade-offs**: lighting lags a few frames behind fast changes (moving sun, new holes),
   and areas that have just come into view are soft for a moment. The pure voxel view keeps some
   speckle on rough rock, because each tiny voxel face is treated as its own surface.
3. **Shadow detail is one voxel** (4 cm near the camera): shadow edges of
   blocks look slightly stepped, and contact shadows thinner than about 6 cm are lost.
4. **Skirts** can poke out as small shards at very sharp lips (cave mouths).
   Proper ring stitching (Transvoxel) is the real fix.
5. **Sharp edges only for built blocks**, aligned to the grid. Arbitrary sharp
   shapes need dual contouring with stored surface normals.
6. **Generation and meshing are on the CPU.**
7. **Far caves**: beyond the first rings only cave mouths exist.
8. **Trees are simple shapes** (rounded crowns, cones), and they vanish beyond about 330 m.
9. **Grass blades and leaf detail are shading, not geometry**: blades only appear within a few
   metres and never stick up past the ground's outline.
10. **Water is a flat level, not simulated**: it doesn't flow into holes you dig, has no waves
   or caustics, and its reflections are lit simply. Under the water line the camera sees no water.
11. Not run here: real mouse and keyboard input, `--ring 32` and `--ring 64` in hybrid mode.

## Steady shadows and calm tree crowns

- Lighting rays always start in the finest voxels loaded at the lit point, whichever
  detail level the mesh pixel came from. Where two levels cross-fade, neighbouring pixels
  used to be shadowed by two different versions of the same tree.
- Half-resolution lighting is reprojected and upsampled at the exact pixel each sample was
  taken at, so shadow edges no longer shift by a pixel from frame to frame.
- Tree crowns sway by 1 cm, slowly. Leaf detail is computed from the un-swayed position,
  and fine gaps, leaf clusters and loose leaves fade out before they become pixel-sized.

## Code review fixes

**Bugs**
- A full GPU pool no longer leaks the half of a chunk that did fit.
- Save files are checked on load (radius, material, shape); a damaged file is
  refused instead of freezing the program. Saves are written beside the old
  file and swapped in, so a crash mid-save cannot destroy it.
- Walking moves at most 8 cm at a time, however fast you fall or however long
  a frame takes, so thin floors and walls can no longer be skipped through.
- A crash while generating a chunk no longer stalls loading: that chunk stays
  at coarser detail and a message is printed.

**Speed**
- Queued chunks nobody is waiting for any more are dropped, and the rest are
  re-sorted around the camera whenever the rings move. Flying 700 m in the
  test went from 121 s to 23 s of loading.
- Loading a save regenerates each touched chunk once, not once per edit.
- Edits are indexed by 20 m columns, and an edit swallowed whole by a later
  one of the same kind is dropped. Each click no longer copies the edit list.
- Only the grid words that changed are sent to the GPU, and the per-group
  "loaded" and "occupied" facts are kept as counters instead of rescanning
  each ring.
- All visible chunks are drawn with one batched call where the GPU allows it
  (printed at start-up). Set `VOXEL_NO_BATCH=1` to go back to one call per
  chunk if a driver misbehaves.
- The pool allocator finds the best-fitting hole through an index instead of
  scanning.

**Housekeeping**
- `cargo clippy` is clean.
- The mesher is six named steps instead of one 340-line function; its output
  is bit-for-bit what it was.
- The shaders are split into files with one shared header (see the table
  above); the rendered pictures are bit-for-bit what they were.
- The animation clock wraps every 6 hours instead of every hour. Worker
  threads stop cleanly on exit.

**Tests**

    cargo test --release                  # 15 quick tests, no GPU needed
    cargo test --release -- --ignored     # 2 picture tests (GPU, about a minute)

The picture tests render two fixed views and compare them with
`tests/ref/*.png`. After a change that is meant to alter the picture, run them
with `UPDATE_REF=1` to store the new pictures.

## Shadows that stay sharp when you stop

Half-resolution lighting looks at a different one of its 2x2 screen pixels
each frame. Its history was shifted half a pixel to match, every frame, and
each shift blurred it a little. With the long history kept while standing
still, shadows washed out within seconds. Now the pattern only advances while
the camera moves, and while it is still each pixel reuses its own history
untouched. `--moving N --hold` reproduces the standing-still case.

## Shadows that stay dark while you move

Two things made shadows blur and go pale whenever the camera moved:

- Every chunk that streamed in cut the lighting history of the whole screen
  to 6 frames. Walking streams chunks almost constantly. Now only the
  player's own edits do that, for under a second.
- With little history, the denoiser blurred sun shadow across shadow edges,
  up to about 20 pixels. It now refuses taps on the other side of an edge
  (`sigma_v` in `shaders/denoise.wgsl`).

`--moving N --settle M` renders N frames of which the last M stand still, to
compare "still moving" with "stopped" at the same camera position.

## Lighting cost: timing, draw order, and settled pixels

- **Readout (F1).** The lighting time is split into `TRACE` (rays and
  history), `BLUR` (denoiser), `SHADE` (final shading) and `BLOOM`.
- **Draw order.** Visible chunks are drawn nearest first, so hidden pixels
  are rejected by the depth test before they cost anything. The picture is
  unchanged.
- **Settled pixels take turns (F8, on by default).** Where the light has been
  steady (at least 6 samples, clearly lit or clearly shadowed, no recent
  change within two pixels), only one pixel of every 2x2 block is traced each
  frame and the others carry their light over. Soft shadow edges, dappled
  light, water and glossy surfaces are always traced. A sample that
  contradicts a pixel's history gets it retraced next frame; a second
  contradiction marks a real change, and that pixel and its neighbours go back
  to every-frame tracing for 12 frames. For under a second after an edit
  nothing is skipped.
- **F10** paints skipped pixels blue and traced ones red. In the test views
  52 % (walking) to 71 % of surface pixels were skipped per frame; the picture
  differed from skipping-off by 0.3 to 0.4 levels out of 255 on average.
  `--features 975` turns skipping off, `--features 1023` adds the F10 view.

## Lamp light and water that look the same moving or still

- **Lamp.** The lamp's light used to be part of the blurred half-resolution
  bounce light, so the relief of a lamp-lit wall was smoothed away while
  walking and came back blocky when standing. Now only the lamp's
  *visibility* is traced there; its light is computed in the shading pass at
  full resolution with the detailed normal, exactly like the sun's.
- **Water.** The traced mirror image is now that of a flat mirror, which is
  smooth and can be reused across frames without smearing (history is looked
  up where the mirrored thing was on screen, not where the water surface
  was). The ripples are added in the shading pass at full resolution by
  looking the image up a little to the side, by an amount set by the tilt of
  the ripple.

## Faster frames

Measured on an RTX 3060 laptop GPU at 1280x720, walking (`--moving 300`):
GPU time per frame fell from 8.0 to 6.0 ms in the meadow view and from 11.8
to 8.3 ms among trees (`--ring 16`); at the default ring size 300 frames took
3.4 s instead of 4.2 s.

- **Per-pass GPU times in headless runs.** `--screenshot ... --moving N` now
  prints the average milliseconds per pass, so a change can be measured
  without a window.
- **Sun shafts use one ray per pixel, not four.** Mist has no edges and is
  already averaged over frames and neighbouring pixels.
- **Later bounces are followed by chance.** After the first bounce a path
  continues with a probability equal to the light it still carries, and
  counts for the paths that stopped. Same light on average, fewer rays.
- **Settled pixels that skip a frame sit together on the GPU.** The GPU runs
  neighbouring threads in lockstep, so one skipped pixel between traced ones
  saved nothing. Threads are now laid out in four bands by whose turn it is.
- **Threads take pixels off a queue.** Rays differ wildly in length, and with
  one thread per pixel well over half of all steps were threads waiting for
  the longest ray among their neighbours. Now a first pass (`light_find`)
  queues the pixels that need rays, and in the ray pass (`light_rays`) a
  thread takes the next pixel as soon as its own is done; a third
  (`light_store`) blends with history. For that the tracer takes one step at
  a time (`ray_begin`, `ray_step`) and a pixel's rays are a list of stages
  (`job_advance`). Threads step `RAY_BURST` (16) times between two looks at
  what to trace next: that look costs many steps' worth, and the whole group
  waits for it. Trace pass about 18% shorter (4.6 to 3.8 ms on an RTX 3060
  laptop at 1280x720); pictures unchanged.
- **Terrain triangles facing away are dropped.** The mesher winds solid
  ground, rock and walls counter-clockwise seen from outside (it knows the
  outside from the voxels), and puts them first in each chunk's index list.
  Tree crowns, skirts, blades and leaves follow and still show both sides.
- **No pinholes where detail levels hand over.** The two levels' tests could
  both reject a pixel; back faces used to hide that. They now overlap a little.
- **Shading** no longer works out the neighbouring ground's colour away from
  a grass border, nor the same noise or the overhead sky twice.
- **The draw list** only visits slots that hold a mesh (0.8 to 0.4 ms of CPU
  per frame at the default ring size).

Tried and dropped, because they measured no gain here: remembering tree nodes
between ray steps, coarser voxels for bounce rays, link-time optimisation.

## Lake reflections that look the same moving or still

Standing still, the lake's mirror image turned grainy and sparkled; walking,
it was smooth but flickered a little. Standing, each mirror ray went through
the same point of its pixel every frame and picked out a speckle of the
mirrored voxels; walking, the image was smoothed by being moved across the
screen each frame, but had a short memory.

- Each frame the mirror ray now goes through a new random point of a soft
  spot around its pixel (`MIRROR_SPREAD` in `shaders/light_pass.wgsl`),
  moving or not. The spot is wider while standing, to match the smoothing
  that walking adds.
- One rule sets how much a new sample counts: about a seventh while moving
  (it was a third, hence the flicker), falling slowly while standing.

On open water the fine grain now measures the same walking, one second after
stopping and five seconds after (3.7 on the test's scale; it was 4.1 walking
and 4.9 standing).

## Temporal anti-aliasing

Small things far away (trees across the lake) flickered while walking
sideways: a tree a few pixels wide shows a different set of pixels each time
it crosses a pixel boundary, and FXAA only smooths one frame at a time.

- **Jitter and blend** (`taa` in `shaders/composite.wgsl`). Every frame the
  mesh is drawn shifted by a different fraction of a pixel, and each pixel is
  blended with what the same spot of the world showed last frame (found from
  the pixel centre, sampled with a sharp filter, and kept within the range of
  the pixel's present surroundings so stale colour cannot linger).
- **Textures are shaded at the pixel centre**, whatever the shift, so the
  jitter varies what an edge pixel shows without making fine texture shimmer.
- **The detail-level cross-fade and loose leaves really fade now.** Their
  speckle pattern changes every frame and the blend averages it.
- **Standing still, each new frame counts for less** (`TAA_NEW_STILL`, 2.5 %
  instead of 10 %) and history only has to lie between the darkest and
  brightest neighbour. A far tree a pixel or two wide is caught differently
  by every sub-pixel shift, so whatever share of the new frame gets through
  shows as flicker: two seconds after stopping, a distant forest flickered at
  1.45 (0.38 with anti-aliasing off); now 0.60. `--freeze` stops the clock in
  headless runs, which showed the wind was not the cause.
- **Standing still, history is eased back into range, not cut.** Leaves
  against the sky still jumped: in a frame whose nine samples all missed a
  leaf, its remembered colour was replaced at once. History outside the range
  now moves 15 % of the way in per frame (`TAA_PULL_STILL`). Pixels jumping by
  more than 20 levels in one frame, standing among birches with the wind on:
  0.81 % before, 0.03 % after; on a far shore, 0.18 % to 0.03 %.
- Water keeps a shorter memory (its ripples move), which also keeps the lake
  looking the same walking and standing.
- F11, or `--features 927`, switches it off and FXAA back on. `--strafe CM`
  with `--moving N` walks sideways in headless runs.

Measured walking sideways at 3 cm a frame, by how far each frame is from the
average of the frames before and after it: the far-shore trees went from 1.50
to 0.76. The pass costs about 0.35 ms at 1280x720 on an RTX 3060.

## No dawn light through the mountain

With the sun still behind a mountain, patches of the valley floor were lit.
A shadow ray toward a low sun skims the ground for a long way and can use up
its step allowance before it reaches the mountain; it was then counted as
having reached the sun. Now a ray that runs out of steps counts as blocked
(`spent` in `shaders/lighting_core.wgsl`), and sun shadow rays get 256 steps
instead of 160. In the dawn test view the lit area is exactly what a
4000-step limit gives. Bounce rays that run out no longer bring in sky light
either.

Still open: at dawn and dusk the coarse voxels that far shadow rays use block
a little more than the real terrain would, so slopes catch the first sun
slightly late.

## Automatic exposure

The exposure was one fixed number, so night and dawn were close to black.
Now it follows the brightness of the view, like an eye (`meter` in
`shaders/bloom.wgsl`): once a frame the finished picture is measured at 144
points (average of the logarithm, so the sun's disc counts for little) and
the exposure eases toward a goal over a second or so, faster toward darker
than toward brighter.

It only goes part of the way (`METER_STRENGTH = 0.4`, at most 4x): night is
readable but still night, and ordinary daylight is a little darker than the
fixed setting gave (by day the goal is lower: see "Ground and stone, reworked").
The exposure setting still applies on top. F12, or `--features 863`, switches
it off. Cost: about 0.05 ms.

Contact shadows also changed: their eight sample directions are now turned by
a different angle for every pixel and frame, and the anti-aliasing blend
averages them, instead of the same eight everywhere.

Tried and dropped: replacing the random numbers of the lighting rays with
evenly spread sequences. Spread across pixels, the regular pattern clashed
with the blur and made the room noisier (error after 8 frames 3.0 -> 5.1);
spread over time only, the gain was under 1%.

## Detail finer than the voxels

The voxels (4 cm) give the shape and the material. Detail below that is not
geometry: it is read from a small 3D texture where a surface is shaded
(`src/detail.rs`, `rock_detail` in `shaders/materials.wgsl`). So far only
rock has one.

- **The texture** is 128 texels a side, built at start-up from wrapping
  noise: lumps, hairline creases, pits and grit. It stores a height and the
  height's slope, and repeats every 32 cm: a quarter of a centimetre a texel.
- **Read twice**, the second time seven times larger and turned, so the
  repetition does not show and middle-sized relief comes with it.
- **What it changes**: the slope tilts the normal (so the sun picks out the
  grain), pits are darker and duller, high spots lighter and a little shinier.
- **Distance**: the texture carries pre-blurred versions and each pixel reads
  the one matching its size on the surface, so detail melts away instead of
  shimmering. Measured: no added flicker while strafing, no measurable cost.
- Not affected: silhouettes and traced shadows, which stay at voxel size.

The picture is also sharpened lightly after anti-aliasing (`SHARPEN` in
`shaders/blit.wgsl`): each pixel is pushed away from the average of its four
neighbours, never beyond the darkest and brightest of them. It raises the
strafing flicker of far trees a little (0.77 to 0.84; it was 1.50 before
anti-aliasing).

X and Z toggle the two; as `--features` bits they are 256 and 512 (the
default is now 991).

## Art direction: a painted background

The look aims at hand-painted animation backgrounds rather than at a
photograph: few, strong colours, and distance shown by colour.

- **Sky** (`sky` in `shaders/materials.wgsl`): cobalt overhead paling to a
  light blue (not white) at the horizon, a smaller glow round the sun, and
  heaped white clouds with a clear outline and blue-violet rims.
- **Distance turns blue** (`fogged` in `shaders/light_pass.wgsl`): far things
  first take on the blue of the air while keeping their lights and darks
  (blue hills with white snow), and only very far away fade into the sky.
  `AIR_REACH` sets how soon.
- **Palette**: darker, bluer greens for trees and forest against a
  yellow-green meadow, warmer rock and sunlight, so sunlit and shaded sides
  differ in colour (warm against blue) and not only in brightness.
- **Grade** (`SATURATION`, `CONTRAST` in `shaders/blit.wgsl`): a little more
  saturation and an S-shaped curve for firmer darks.

## Seasons

The time of year is one number, the month (`--month`, 0 = the start of
January, default 5.5 = mid-June; keys M and L move it a month at a time and
the world eases there over about four seconds per month). Everything that
follows it is a smooth curve of that number (`shaders/common.wgsl`, "seasons"),
so nothing jumps at a month's border. The world's data does not change with
the season: the shaders decide what is drawn, what casts shade and in what
colour.

- **Each stretch of wood has its own calendar**, up to `TREE_SPREAD` (0.6)
  months ahead or behind (`tree_month`: a noise over the ground, about 5 m
  across), and within a tree the leaves differ again.
- **Autumn colours** (`season_leaf` in `materials.wgsl`): from September
  birches go yellow, oaks orange-brown to rust, camphors red; the last
  leaves are brown. Pines and firs stay green. New leaves in April are pale
  yellow-green.
- **Leaves fall** from October to mid-December and grow back from mid-March
  to mid-May (`leaf_cover`). Near you a leaf card is simply no longer drawn
  once its turn has come (`mesh.wgsl`); far crowns thin out, first in
  patches, then evenly. In deep winter broadleaf foliage is not drawn at all.
- **Bare trees cast bare shadows.** The voxel masses of foliage that give
  the shade thin out in the same way (`leaf_gone` in `lighting_core.wgsl`):
  a ray passes a block whose leaves have fallen, and in winter only twigs,
  boughs and trunks stop it. The pure voxel view shows the same.
- **Grass** dries to straw from autumn and greens again from March
  (`grass_dry`); its blades die back to stubble from mid-October to March
  (`grass_len`), and the soil shows through in patches.
- **Fallen leaves** (`leaf_carpet` in `materials.wgsl`): from late
  September this year's leaves lie on the ground, thick under the broadleaf
  crowns and a scattering in the open; they brown and rot away by mid-March.
  Up close each is drawn: an oval at its own angle with a midrib, veins and
  a darker rim, over and under its neighbours, with a little shadow beside
  it. Further off they merge into the carpet's colour. The mesher marks the
  ground (and the grass on it) that lies under a crown (`mark_canopy` in
  `chunk.rs`, two bits per vertex), so the leaves lie where they fell. Grass
  stands up through them. The litter's own old leaves stay all year.
- **Spring flowers** in the meadow, in drifts, from late March to the end
  of May (`flower_time`).
- **The sun** rises at 6, sets at 18 and climbs to 60 degrees at midsummer;
  at midwinter it is up from 7:30 to 16:30 and no higher than 24 degrees
  (`sky_light` in `main.rs`). It is up to 18% weaker in winter, and the lower
  its course, the longer its light stays golden (`sun_color`).
- **Clock, calendar and sliders.** The time and date show in the top-right
  corner. With the mouse free (Tab or Escape) the sliders appear at the
  bottom: time of day in steps of a minute, date in steps of a day (a month
  has 30). The time slider's knob moves on its own while the day runs (K),
  and the calendar moves on a day at midnight. They are drawn by
  `blit.wgsl` (`clock`); `slider_at` in `main.rs` reads the mouse.
- **Bare trees are whole.** The mesh used to have one surface round a tree
  and its masses of foliage together, so the stretch of trunk or twig inside
  a mass had none of its own and vanished with the leaves. Chunks with such
  masses are now meshed in two parts, the world without them and the masses
  (`mesh_chunk` in `chunk.rs`), and the ray-tracing tree also stores the
  cells a mass hides (`stored_columns`), so they cast shade in winter.
- **Thin foliage holds still.** A leaf or a bare twig is narrower than a
  lighting pixel, and what lies under such a pixel changes with every
  sub-pixel shift of the picture; held to "the same surface", its light
  started over most frames and boiled, most of all in spring and autumn.
  Leaves now take up the lighting history of leaves nearby that are turned
  the same way to the sun, and thin wood that of wood close by
  (`reuse_history` in `light_pass.wgsl`). Leaves also come and go a spray
  at a time, not one by one.
- **Leaves against the sky hold still too.** That part was not the lighting
  (its history is steady there, read back from the GPU) but the picture's
  anti-aliasing: a pixel half on a dark leaf and half on bright sky is
  caught differently by each frame's sub-pixel shift. Three things calm it
  (`taa` in `composite.wgsl`, the sharpening in `blit.wgsl`): standing
  still, the picture becomes the plain average of all frames since the
  camera stopped; history that looks too bright or too dark for one frame's
  samples is only pulled in gently; and strong edges are no longer
  sharpened, which had tripled every wobble left. Moving, a new frame
  counts for a little less than before (0.075, was 0.1). Unsteady pixels in
  the November test view, standing still: 1.38 % before, 0.08 % after;
  flipping back and forth while turning slowly: 0.29 % before, 0.13 % after.
- **Measuring flicker.** `--moving N --settle M --dump DIR` saves the last
  frames of a headless run; the spread of each pixel over those frames is
  the flicker (`--turn RAD` looks around instead of walking, `--freeze`
  stops clouds and ripples). Two traps met on the way: with anti-aliasing
  switched off the display falls back on an edge filter (FXAA) that flips
  single pixels on its own, so "it is worse with TAA off" proves nothing
  about the lighting; and a debug colour written into the picture still
  goes through exposure, tone curve and sharpening, so it shows what the
  display does to it, not the number itself.
- Not done: leaves drifting down through the air, and snow, ice and fog
  (those belong to the weather).

## Trees

Trees are grown by `src/trees.rs` from a handful of numbers per species
(height, girth, where the boughs fork, how far and how steeply they reach,
size and flatness of the foliage clumps). A tree is sticks for trunk and
boughs plus flattened balls of foliage; the terrain turns them into voxels
like everything else, so they cast shadows and can be dug into.

- **Species**: oak (broad dome, 11-19 m), camphor (a rare giant, 24-33 m),
  birch (slender and narrow), pine (leaning trunk, flat pads of needles on
  level boughs), fir (tall cone of tiers) and bushes.
- **Where**: firs on the heights, pines along the shore, oak woods with
  birch groves in between; four layers (giants, canopy, young trees, bushes
  thickest at the forest's edge), each a grid with at most one plant a cell.
- **Distance**: coarser levels grow the same tree with fewer shapes: thin
  sticks are left out and small clumps merge, down to one shape per big tree
  at 2.5 m cells, so forests no longer stop at 650 m.
- **Colour** (`mesh_albedo`): each clump is warm yellow-green where it faces
  the sky and deep blue-green underneath, and trees differ a little in hue.

- **Leaves are sprigs.** Each leaf card is a square that the mesh shader
  cuts into a twig with pointed leaves, or a spray of needles (`sprig` in
  `shaders/mesh.wgsl`). The solid crown behind them is shaded dark and
  bluish, the sprigs in three flat tones, as in a painted background.
- **The oak is grown after photographs of old field oaks** (`oak` in
  `trees.rs`): a short thick trunk dividing low into a few limbs that fork
  crookedly out to a dome wider than the tree is tall. The dome is chosen
  first (points where foliage should be), then limbs divide until each
  point has its twig. A lumpy body mass per limb fills the dome; leaf
  masses at the twig ends stand out from it. In a wood the same oak is
  drawn up: longer trunk, narrow crown. Other species still use a few
  large clumps.
- **Oak leaves** are rosettes of lobed leaves at the twig ends.
- **Clumps are smooth for now.** A ragged version exists (`Prim::rough` in
  `terrain.rs`, switched off in `Sink::clump`): under their leaf cards the
  ragged clumps read as balls covered in polygons. To be revisited.
- **Bushes** come in three habits: a rounded shrub of many small clumps, a
  low spreading one, and a tall one on bare leaning stems.
- **Height bands**, blending into each other: pines in a strip along the
  water, oak and birch below, more and more firs from about 95 m to 140 m,
  then the forest thins and the trees are stunted up to the treeline (about
  185 m, uneven). Crests that stand well above the land around stay bare.

Cost: loading takes about 27 s at the default view distance (18-20 s with
the old toy trees) and about a fifth more GPU memory; frame time is about
the same.

## Higher mountains, taller grass

- Above 125 m the land now climbs faster and faster (`natural_height`), so
  the ranges behind the lake hills reach about 400 m, with bare alpine slopes
  above the treeline and snow from about 270 m. The lowlands are unchanged.
- Grass has three heights by where it grows (`grass_height`): short turf,
  knee-high meadow in broad patches, and scattered tussocks; shorter again
  toward the heights.
- Grass blades reach about 24 m (they used to shrink away within 5 m, so
  the grass seemed to grow as you walked): full density to 10 m, then a
  third as many, wider blades (`update_detail` in `stream.rs`), and taller
  grass lasts further before it shrinks into the ground.

## Showcases: `textures` and `trees`

Two more programs show parts of the world on their own, on a flat lawn, in
a small window: `textures`, one sample of each material per plot (a ball, a
wall, a trunk or just the ground, as suits it), and `trees`, every species
at a few ages. PageDown / PageUp (or Enter / Backspace) go from one sample to
the next and its name stands at the top of the readout; every other key
works as in the world (H / J the hour, M / L the month, Tab and the
sliders). `--plot N` starts at sample N, and `--screenshot` works as usual:
`cargo run --release --bin textures -- --plot 1 --screenshot soil.png`.

They are the same program (`src/lib.rs`; the three `main`s are a few lines
each) with a different scene: `showcase.rs` tells the terrain generator
what the ground is and what stands on it. Chunks, meshes, lighting and
shaders are the real ones, so a material tuned here looks the same in the
world. To add a sample, add a line to `MATERIALS` or `TREES` there.

## Ground and stone, reworked

- **Limestone lies in beds** (`limestone` in `materials.wgsl`): layers
  14 cm thick, each its own tone, some creamier and some bluer, dipping
  gently, with a dark parting between some of them and here and there a
  joint straight across a bed; rain streaks down steep faces. The voxels
  were already coloured by bed; the fine look now follows the same beds
  (it was smooth noise with cracks at random). Its relief is read four
  times as wide as tall, so ledges run along the beds, and it is chalky
  (roughness 0.86, was 0.62; no polish on the high spots).
- **Soil** is a grey-brown earth (it was a brick orange), darker and damper
  in patches, paler and drier in others, cloddy here and smooth there, with
  small round stones. The pebbles lying in it are dull now: they flashed
  white in the sun.
- **Leaf litter** is dark humus with last year's leaves on it, each drawn
  like the autumn ones (`leaf_carpet`), brown and greyed. It was orange
  flecks on a 5 cm grid.
- **Grass gives way to bare ground over a band**, not at a line
  (`grass_cover` in `terrain.rs`): toward soil or litter there are fewer
  tufts, the blades get sparse and short, and the soil shows through in
  patches that grow toward the edge (`mark_cover` in `chunk.rs` gives each
  grass vertex the number; `composite.wgsl` breaks the turf up by it).
- **Grass gives way to rock the same way.** The line between the two
  wanders smoothly (it was decided column by column with a random number,
  which gave a band of single cells of grass and rock: a scatter of
  triangles). The turf thins toward it, and a ragged rim of soil lies on
  the rock before the grass starts. Border triangles are drawn as the rock
  (`compact` in `chunk.rs` puts the rock corner first), so the edge is
  drawn inside them and not along their sides.
- **The border is as sharp as the textures on either side.** Its edge is
  cut by 5 cm and 2 cm noise within a narrow step (it was a wide blend,
  which read as a blur), and each side keeps its own relief. Moss on rock
  ends crisply too. Loose pebbles are no longer meshed beyond the finest
  ring, where they showed as pale triangles.
- **Daytime exposure** aims lower (`METER_KEY_DAY = 0.20`, night keeps
  0.30): the test view by day is a tenth darker.
- `vnoise` takes any feature size now. With a size that did not divide the
  ring's origin its pattern could shift when the rings re-centred.

## A cheaper mesh pass in the woods

In a wood the mesh pass was the longest of the frame: 9.9 ms at 1280x720
in the test view below, with the lighting at 5.7 ms. Switching kinds of
geometry off one at a time showed where it went:

- **The masses of leaves were a third of all triangles** in the two finest
  rings (18 M of 55 M loaded around a wood): a round shape at 4 cm cells,
  which `simplify` cannot flatten, although a mass is only drawn from 15 m
  off and its holes and ragged edge come from a noise, not from the mesh.
  `coarsen` in `chunk.rs` now merges their vertices by blocks of 24 cm
  (32 cm in the second ring): 5 M triangles instead of 18 M.
- **Foliage pixels did work they then threw away.** In full leaf the
  falling-leaves noise is skipped (it can remove nothing), and the cheap
  distance tests come before the drawing of the leaves.

| view (1280x720, June) | mesh before | after |
|---|---|---|
| in the wood, `--cam " -162.2,1.6,464.5,14.35,0.26"` | 9.9 ms | 5.4 ms |
| meadow with trees, `--cam " -100,3.5,455,-0.2,-0.05"` | 5.9 ms | 4.0 ms |

Loaded there: 81 M triangles and 1220 MB before, 68 M and 1052 MB after.
What is left is mostly the number of triangles itself (3 ms of the 5.4
with every pixel thrown away), spread over all rings.

## Weather

`weather.rs` keeps the state of the air; the shaders only draw it. One
number says what the sky is doing, from 0 (clear) to 1 (thunderstorm), and
everything else follows from it and from the temperature.

- **It changes by itself.** Fronts pass every day or two of game time.
  Summers are sunnier and winters greyer, but every month has both: in
  July and August the sky is clear or fair half the time and it rains an
  eighth of it; in January it is clear a sixth of the time and snows or
  rains nearly half. Thunderstorms are rare and only in summer: about one
  afternoon in twenty at its height, none from October to May. The sky
  eases from one state to the next over half a minute; O / P or the
  WEATHER slider hold it where you put it, Y lets it go again.
- **Temperature** follows the season (about -2 C in January, 20 C in July
  at the lake), is 5 degrees lower at night under a clear sky (less under
  cloud), drops in rain, and falls 6 degrees per 100 m of height. U / I or
  the TEMP slider shift it. The clock in the corner shows the temperature
  where you stand and the weather in a word (CLEAR, FAIR, CLOUDY, GREY,
  SHOWER, RAIN, STORM, FLURRY, SNOW, BLIZZARD, FOG).
- **Clouds are volumes**, marched through in `clouds` (`materials.wgsl`)
  with a 64-cubed noise texture made at start-up (`clouds.rs`, 1 MB).
  Fair-weather heaps with flat bases, a broken layer, a closed grey deck
  that sinks as rain sets in, and storm towers 4 km deep. They are lit by
  the sun through their own depth (white tops, dark bases, bright rims
  toward the sun, sunset colours), cast moving shadows on the ground,
  drift with the wind, and show in the lake. They are drawn only as far as
  the ground behind them, so a peak in cloud fades into it, and the camera
  can fly up through the layer.
- **Rain and snow** fall when the number passes 0.6: rain where it is
  above freezing at your height, snow where it is below, so a shower at
  the lake is a snowfall on the mountain. Rain wets the ground (darker,
  shinier, puddles in level hollows) and rings the lake.
- **Snow settles** while it falls below freezing, band by band of height
  (16 bands of 30 m), and melts only above 0 C (faster the warmer it is,
  and in rain): first a dusting in patches, then
  white ground, grass buried blade by blade, boughs loaded on top. Steep
  rock stays bare longest. The world starts with what the season would
  have left (snow down to the lake in January, on the peaks in spring).
  Up to a metre can lie (a blizzard adds a few centimetres a game hour),
  and deep snow raises the ground itself, by up to 60 cm, so boulders and
  the feet of trees are buried.
- **Only where it can fall.** Each lit point sends a ray up toward where
  the weather comes from (straight up in calm air, leaning a little into the
  wind), aimed anywhere within some 20 degrees of that. Under
  a roof or in a cave nothing lies and nothing is wet, at any distance;
  under a tree less lies, by how much wood is overhead, thinning out
  without an edge.
- **The lake freezes** in a lasting frost, from the shallows inward: dark
  thin ice first, then pale ice with cracks, then snow on it.
- **Blizzard:** the worst of the weather (above 0.9) where it is
  freezing, in place of the thunderstorm: far more snow, driven by the wind
  in gusts, some 30 degrees off the plumb line, visibility down to some tens of metres,
  and snow piling up two and a half times as fast. By itself it is rare
  (two or three a winter), but once begun it lasts: from half a day up
  to three days, through the night. It goes by the temperature where you
  stand, so a storm at a mild lake is a blizzard on the mountain.
- **Lightning** in a storm: a forked stroke from the cloud base, the cloud
  lit from inside, the land lit for an instant.
- **Mist** lies over the low ground on calm, cool mornings and burns off;
  some days it is **fog**. **Sun rays** show only with a low sun, broken
  cloud and damp air.

What keeps it steady:

- Rays through cloud and haze start at an offset of their own in each
  pixel, moved on every frame by the golden ratio, and the anti-aliasing
  blends the frames: smooth clouds. (A fixed offset left a stipple on
  them.) With a still camera the sky differs from frame to frame by 0.47
  of 255 on average under broken cloud and 0.24 under a closed deck (a
  clear sky: 0.53, the lake's ripples and stars).
- A low sun under a closed sky lights neither the clouds nor the ground
  (`low_sun_let_in`): a storm at sunrise had orange streaks and patches.
- Rain, snowflakes and the lightning stroke are drawn in the display pass
  (`vs_fall`, `bolt` in `blit.wgsl`), after the anti-aliasing, which
  would smear them. They are the only parts meant to change every frame.
- Every drop and flake is a point in the world, not on the screen: three
  grids of cells fixed in the world (30 cm, 1 m and 3.7 m cells, out to
  26 m), each cell with up to two particles, each grid falling and
  drifting at its own speed. One small square is drawn for each particle
  of the 16 x 16 x 16 cells round the camera. So rain passes by as you
  walk, falls the right way wherever you look, feet and zenith included,
  and close flakes are six-armed stars that turn as they sink. (Walking
  every pixel's ray through the grids instead looked the same and cost
  1 to 2.4 ms; the squares cost 0.1.)
- Nothing falls indoors. `shelter.rs` keeps a map of the topmost solid
  thing in each 32 cm column within 10 m of the camera (from the voxels
  you walk on, a fraction of a millisecond a frame): no drop or flake is
  drawn under a roof, a cave or a block you built, and under a tree some
  of them are left out, more the denser the crown.
- Where snow lies under cover is the average of the last 64 rays of each
  lighting pixel, an eighth of the pixels asking each frame. One ray says
  all or nothing, and with fewer the snow's edge under a bough crept
  about. Measured under bare trees with snow lying, camera still: the
  picture changes by 0.78 of 255 from frame to frame with the rays and
  without. Snow needs more than a tenth of the rays to find the sky:
  otherwise the floor under each window of the house went white.
- During a flash the anti-aliasing takes half of each new frame and the
  exposure meter stands still, so the flash is sharp and leaves no glow or
  dark picture behind.

Cost at 1280x720. Shading pass: 1.6 ms under a clear sky, 2.4 ms with
fair-weather clouds, 2.8 ms under a grey deck, 3.2 ms in rain in the
wood, and up to 5.4 ms with the camera inside the cloud layer. Display
pass: 0.1 ms dry, 0.2 ms in rain, snow or a blizzard. Lighting rays, for
the ray up into the weather: 0.2 to 0.6 ms more on an open slope and up
to 0.8 ms more walking in a wood, while anything falls, lies or is wet;
about 0.2 ms of that stays in dry weather. The lighting history grew
from 5 to 6 values a pixel (about 30 MB more at 1280x720, kept at full
resolution twice). Load time is as before.

Limits: snow and ice are drawn, not built: the raised ground is the
picture only, so you wade through deep snow at the old ground level and
swim through the ice. The ground is raised by height alone, also under a
crown or a rock ledge where no snow is then drawn on it. Twigs, boughs
and crowns are not asked whether they are under cover. Flakes are held
back by the 10 m map round the camera, so through a far-off open door
some can be seen falling inside, and a stray one shows close to a wall.

## Materials

Every ground and building material now has detail finer than the voxels,
not just rock. Three small repeating 3D textures (`src/detail.rs`) and a
recipe per material (`recipe` in `shaders/materials.wgsl`):

| Texture | Looks like | Used by |
|---|---|---|
| rock | lumps, patches of hairline cracks, pits | rock, pebbles, masonry |
| grain | packed crumbs and grit | soil, leaf litter, sand, snow, roof tiles |
| fibre | ridges and furrows | bark (stretched up the trunk), planks (along the plank) |

A recipe says which texture, how often it repeats along each axis, and what
its height does: how far it tilts the normal, lightens and darkens the
colour, darkens the lowest spots, and changes the gloss.

Palette, after painted backgrounds: ochre soil, cream sand, slate-blue deep
rock, warm grey bark, cream stone walls, terracotta roof, weathered planks,
a less orange lamp, and moss in patches on the tops of rocks.
