# Karst

A destructible voxel world with a hybrid renderer, in Rust on
[wgpu](https://wgpu.rs) (Vulkan, Metal, DirectX 12).

- **Voxels, 4 cm near the camera**, in nested rings four times coarser
  each, out to about 10 km. Each chunk is kept on the GPU twice: as a
  sparse 64-tree for rays and as a smooth surface-nets mesh for drawing.
- **Rasterized, then ray traced.** The meshes fill a G-buffer; sun, lamp,
  bounce and mirror rays are then traced through the voxel trees in
  compute shaders, one sample a pixel, and cleaned with temporal reuse and
  an edge-stopping blur. Nothing is baked: dig a hole and the light
  follows.
- **All procedural.** Terrain, caves, six species of tree, materials,
  volumetric clouds, the moon and the stars are functions of position,
  date and hour. The only file read is the list of your edits.
- **A year of it**: seasons, weather that evolves by itself, snow that
  accumulates and melts, a day and night cycle, a night sky that turns.

About 15,000 lines of Rust and WGSL, no engine. An RTX 3060 laptop GPU
runs it at about 65 frames a second at 720p. How it all works is in the
[technical notes](docs/TECHNICAL.md).

## Day and night

![A summer day from midnight to midnight](docs/media/day.webp)

All light is traced each frame at half resolution: sun visibility to a
random point of the disc, one bounce path continued by chance, a shadow
ray to the lamp in the house. Sun light filters through foliage instead of
stopping at it. Exposure follows the picture like an eye, part of the way.
At night the star sphere turns about a pole 48° up, once a day plus once a
year; the moon has a 29.5-day cycle on its own tilted path, so it rises at
a different hour and place each night; meteors come in two showers a year.

## Seasons

![A year by the lake, from summer to summer](docs/media/seasons.webp)

One number, the month, drives everything, and the world's data never
changes with it: the shaders decide what is drawn and what casts shade.
Leaves turn and fall a spray at a time, each patch of wood up to 0.6
months ahead or behind; the foliage voxels thin out for the rays in step,
so bare trees cast bare shadows. Grass dries to stubble, the sun's course
drops from 60 to 24 degrees, the lake freezes from the shallows inward.
Snow is a depth per 30 m band of height: it builds while it snows below
0 °C and melts above it, later on the heights, and the mesh pass raises
the ground by up to 60 cm under it.

(This film is scripted: the sky is held clear all year, so its snow
arrives without a cloud.)

## Weather

![A winter noon: sunshine, rain, snow, a blizzard, sunshine, thaw](docs/media/weather.webp)

One number from 0 (clear) to 1 (storm), plus the temperature, decides the
rest; left alone it evolves as fronts pass, with sunnier summers and
winter blizzards. Clouds are a volume marched through a 64³ noise texture,
lit through their own depth, and they shadow the ground with the same
function. Rain and snow are instanced quads at points fixed in the world
(three grids of cells, 0.2 ms a frame). Where snow may lie is traced:
each lit point sends a ray up into the wind and averages the last 64
answers, so nothing settles under a roof and less under a tree. It is
6 °C colder per 100 m, so rain at the lake is snow on the mountain.

## Water

![The brook by the house, falling from pool to pool](docs/media/river.jpg)

Rivers are a pure function of position: a hashed spring per square
kilometre, routed to the cheapest lake by Dijkstra over a 48 m grid, its
bed carved into the terrain and never rising. Width, depth and speed come
from Manning's formula, steep reaches are stepped into pools and falls,
and the shader turns speed, depth and slope into a calm clear stream, a
foaming torrent or a white fall (foam where the Froude number passes 1).

That is where a river begins, not what it is. Within 80 m of the camera
the water is simulated: an amount in each voxel of 16 cm, passed down and
sideways 240 times a second by a cellular automaton that asks only which
of its neighbours are solid. So it runs where the ground lets it. It
backs up behind a boulder or a built block, fills a hole dug in its bed,
spills over the lowest point of a bank, and follows a channel dug lower
than its bed.

![The same brook turned out of its bed down a channel dug by hand](docs/media/diverted.jpg)

A stream can be dammed or turned aside: the old bed runs dry
below the cut and the water keeps to the new one. The simulation is
local, and its spring is often out of reach; where the moving part ends,
the standing water sends on a slow average of the flow that last ran
through it, in and out, so a river runs at every place it enters and
goes on the way it last went. (The edits are what is saved, not the
water: reloaded, it starts from the generated river and finds the new
channel again. And seen from further than 38 m a diverted river is still
drawn in its generated bed.)

It is drawn twice over. Out to 40 m the cells fill a 3D texture with
their distance to the water's surface, and the shader follows each
pixel's ray to where it enters the water: a smooth surface at any angle,
falls as curtains frayed into strands. Beyond that the river is the
generated one, part of each chunk's mesh at every level of detail like
the ground, so a fall shows from across the valley; between 30 m and
38 m the one gives way to the other pixel by pixel.

## Destructible

![A smiling face dug into the lawn](docs/media/smiley.jpg)

Left click subtracts a sphere from the field, right click adds a brick
with sharp edges. An edit is 18 bytes in an ordered log, applied at every
level of detail by the same code that places trees and boulders; a click
rebuilds the touched chunks of all rings (64-tree and mesh) in about
30 ms, and the lighting has caught up within a second. The save file is
that log. This face is 59 of them, made by `--smiley`.

## Voxels underneath

![The view of the films above, as the voxels it is made of](docs/media/voxels.jpg)

The view of the films above with `V`: primary rays traced through the 64-trees instead
of the mesh. These are the voxels every shadow, bounce and reflection in
the other pictures was traced against. Each is 4 cm here, 16 cm from 33 m,
64 cm from 133 m. Grass blades and leaf sprigs are mesh-only detail.

## Run it

Needs [Rust](https://rustup.rs) and a GPU with about 1 GB of memory to
spare (`--ring 16` needs a quarter of that).

```
./karst.sh            # Linux, macOS; karst.cmd on Windows
cargo run --release   # the same
```

Click in the window for mouse look; `Esc` releases it.

| Key | |
|---|---|
| `W` `A` `S` `D`, `Space`, `Shift` | walk, jump, run; `F` switches to flying |
| Left / right click, wheel | dig / build, size of the tool |
| `K`, `H` / `J`, `M` / `L` | run the clock; an hour, a month on or back |
| `O` / `P`, `U` / `I`, `Y` | weather clearer / worse, colder / warmer, back to itself |
| `Tab` | free the mouse: sliders for hour, date, weather, temperature |
| `V` | voxel view |
| `F1` | readout: frame time, GPU time per pass, triangles, memory |
| `F5` / `F9` | save / load edits |

Options include `--tod 22` (hour), `--month 0.5`, `--weather 0.8`,
`--ring 16`, and a headless mode (`--screenshot out.png`). The full list
of keys and options is in the [technical notes](docs/TECHNICAL.md#running-options-tests-tools).

## Also here

- `tools/viewer.sh` (`.cmd` on Windows): every material and every tree on
  a test lawn, through the same renderer. Pick one from the list on the
  left, zoom with the wheel, turn round it with the right button held,
  and run the year to watch a tree through the seasons.
- `tools/readme-media.sh`: renders everything on this page from the real
  program in headless mode (needs ffmpeg).
- `cargo test --release`: 32 unit tests; `-- --ignored` adds two picture
  tests against stored renders.
- [docs/TECHNICAL.md](docs/TECHNICAL.md): the world, meshing, tracing,
  denoising, weather, the night sky, measured costs, known limits.
