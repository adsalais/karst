# Karst: technical notes

How the program works as it stands, what it costs, and what is known to be
wrong. For pictures and how to run it, see the [README](../README.md).
Numbers are from an RTX 3060 laptop GPU (6 GB) at 1280x720 unless said
otherwise.

## Contents

1. [Overview](#overview)
2. [The world](#the-world)
3. [Geometry](#geometry)
4. [Lighting](#lighting)
5. [Shading and display](#shading-and-display)
6. [Trees and seasons](#trees-and-seasons)
7. [Weather](#weather)
8. [Water](#water)
9. [Night sky](#night-sky)
10. [Editing, saving, walking](#editing-saving-walking)
11. [Felling trees](#felling-trees)
12. [Keeping the picture steady](#keeping-the-picture-steady)
13. [Cost](#cost)
14. [Source map](#source-map)
15. [Running, options, tests, tools](#running-options-tests-tools)
16. [Known limits](#known-limits)

## Overview

The world is a signed "how solid" field sampled on voxel grids: 1 cm cells
within some 5 m of the camera, then 4 cm out to some 40 m, and four times
coarser in each ring further out. Every chunk
of it is kept in two forms on the GPU:

- a **sparse 64-tree** of the voxels, which rays are traced through;
- a **smooth triangle mesh** of the same surface, which is rasterized.

A frame is: rasterize the meshes into a G-buffer; trace sun, lamp, bounce
and mirror rays from each visible point through the voxel trees; clean the
traced light with history and an edge-aware blur; shade at full
resolution; anti-alias over time; tone-map. Nothing is baked, so digging a
hole or moving the sun changes the light within a few frames.

Nothing is loaded from disk except the player's edits. Terrain, trees,
materials, clouds, the detail textures and the night sky are functions of
position, date and hour.

## The world

**Rings.** Only a set of nested cubes round the camera is resident
(`stream.rs`). Ring `l` has cells of `4^l` times the base cell and is, by
default, 32 chunks of 64 cells wide; five rings reach about 10 km.

| ring | cell | guaranteed out to |
|---|---|---|
| 0 | 4 cm | 33 m |
| 1 | 16 cm | 133 m |
| 2 | 64 cm | 530 m |
| 3 | 2.6 m | 2.1 km |
| 4 | 10 m | 8.5 km |

Each ring is a toroidal grid of chunk slots, so moving only generates the
slab that entered. Memory depends on view distance, not on where you are.
The shaders see coordinates relative to each ring's origin, so a
centimetre is exact anywhere.

**Generator** (`terrain.rs`). Pure functions of integer centimetre
coordinates, evaluated on integer lattices: identical on every thread, at
every level, any distance from the origin. Hills, ridged ranges to about
400 m, stepped limestone outcrops, boulders and pebbles, a lake
level with sandy shores, surface kinds (turf, meadow, soil, litter, sand,
rock, alpine snow) with wandering borders, and one stone house with a lamp.
Trees, boulders and the house are lists of simple shapes (ellipsoid, box,
cylinder, cone, prism) applied to the field by the same code as edits.

**Chunks** (`chunk.rs`). Occupancy is one `u128` per column, so filling,
carving and the "is this voxel exposed" test are bit operations. Only
exposed voxels are stored. One height tile serves a whole vertical stack;
chunks wholly above or below the surface cost nothing. The hottest loop, applying the shapes near each surface point,
runs as a compute pass (`shapes_gpu.rs`, `shapes.wgsl`): worker threads
hand their chunks to one service thread that batches them. `--cpu-gen`
does it on the CPU.

**Streaming.** Worker threads generate nearest and coarsest first; queued
chunks nobody waits for any more are dropped. A finished chunk is written
into free ranges of GPU pools (tree nodes, materials, vertices, indices);
nothing else is re-uploaded. A coarse chunk is replaced by its finer ones
only when all of them have arrived, and until then rays fall back to the
coarser ring, so loading never shows a hole.

## Geometry

**Meshing** is surface nets: one vertex per grid cube the surface passes
through, at the mean of the edge crossings. Vertices touching a built
brick stay on the grid, so blocks have flat faces and sharp edges.
Neighbouring chunks compute identical border vertices. Where a ring meets
a coarser one, skirts cover the mismatch, and over the last fifth of each
ring's reach both levels are drawn and dithered into each other.

**Simplification.** Vertices in the same 2- or 4-cell block merge when
they share a material and lie on a plane to 0.3 cell. Masses of foliage,
which are round and only ever seen from 15 m, are merged by 24 to 32 cm
blocks (18 M triangles became 5 M around a wood).

**Fine geometry** exists in the nearest ring only and is part of the chunk
mesh, so digging removes it: grass blades (full density to 10 m, thinner
to 24 m, three heights by where they grow), leaf cards that the vertex and
fragment shaders cut into sprigs, and needles. Further off the grass is a
parallax effect in the shader: each pixel's ray is marched through a 7 cm
layer of procedural blades.

**Culling.** Back faces of solid ground are dropped (the mesher knows the
outside). Chunks are drawn nearest first. Occlusion culling
(`occlusion.rs`) reduces the depth buffer to one farthest distance per
16x16 tile, reads it back a frame or two later, and leaves out chunks
whose padded box is wholly behind it; it errs toward drawing. Visible
chunks go out in one batched draw where the GPU allows
(`VOXEL_NO_BATCH=1` turns that off).

## Lighting

All of it is compute passes over one module (`lighting_core.wgsl`,
`materials.wgsl`, `light_pass.wgsl`, `denoise.wgsl`, `composite.wgsl`,
`bloom.wgsl`).

**Tracing.** A ray walks ring, chunk grid, then the 64-tree, with three
levels of empty-space skipping (a bit per 4x4x4 chunks, the chunk grid's
own "empty for N layers" count, the tree). It resumes from the node the
last step ended in. Shadow and bounce rays stop at coarser nodes with
distance and continue into coarser rings. Rays start a little above the
mesh and ignore voxels until about 1.6 cells above the surface plane, so
the voxel staircase under a smooth slope does not shadow it.

**What a pixel traces** (`job_advance`): the mirror ray of water or a
glossy surface; a sun ray to a random point of the disc; a lamp ray when
the lamp is within 18 m; one bounce path, continued by chance according to
the light it still carries; on the shaded side of a crown, whether the
crown itself is in the sun; and, when
anything is falling, lying or wet, a ray up into the weather (see
[Weather](#weather)). The sun and the lamp are stored as *visibility*
only: their light is computed later per screen pixel with the detailed
normal, so relief and shadow edges stay crisp.

**Foliage is not a wall.** A sun ray loses part of its light in each of
the first two 70 cm of leaves and half the rest filters down, but only if
the sun reaches the tree at all: the ray looks on past the foliage and
gets nothing if it meets a hill. A ray that runs out of steps counts as
blocked, which is what stopped dawn light coming through mountains.

**Scheduling.** Rays differ wildly in length and GPU threads run in
lockstep. So `light_find` queues the pixels that need rays, `light_rays`
lets each thread take the next pixel off the queue the moment its own is
done (the tracer is written as `ray_begin` / `ray_step` and a pixel's rays
as a list of stages), and `light_store` blends with history. This cut the
trace pass by about 18 %.

**Resolution.** Lighting is traced at half resolution by default (F7):
each lighting pixel samples one of its four screen pixels, a different one
each frame while the camera moves, and is upsampled using only lighting
pixels on the same surface.

**Denoising.** Light is kept without surface colour, so it can be reused
and blurred without smearing texture.
- *History*: each point's light is looked up where the point was on screen
  last frame, if it is the same surface. About 32 frames while moving, 6
  just after an edit or while the light changes, unlimited standing still.
- *Settled pixels take turns* (F8): where light has been steady, one pixel
  of each 2x2 block is traced per frame; a contradicting sample puts a
  pixel and its neighbours back on every frame. 52 to 71 % of surface
  pixels skip a frame in the test views, for 0.3 to 0.4 of 255 difference.
- *Blur*: four edge-stopping passes (taps 1, 2, 4, 8 apart), weaker as
  history grows, never across a shadow edge.

## Shading and display

**Composite** (`composite.wgsl`) shades every screen pixel: procedural
albedo and normal per material (bedded limestone, cloddy soil, leaf litter
with drawn leaves, masonry, planks, tiles), GGX highlight, Fresnel sky
sheen, contact shadows in screen space, what the weather left on the
surface, the lake (depth tint, the traced mirror image displaced by the
ripples, caustics on the bed), distance haze that turns far things blue
before it fades them, and the volumetric clouds over everything.

**Detail below the voxel** (`detail.rs`): three 128-cubed textures made at
start-up (rock, grain, fibre), each a height and its slope with mip
levels, read where a surface is shaded. They tilt the normal and shade
pits and high spots. Silhouettes and traced shadows stay at voxel size.

**Temporal anti-aliasing** (`taa`): the mesh is drawn with a sub-pixel
jitter and each pixel is blended with what the same world point showed
last frame, clamped to its present neighbourhood. Textures are shaded at
the pixel centre whatever the jitter.

**Display** (`blit.wgsl`): light sharpening that leaves strong edges
alone, bloom from a quarter-resolution blur, automatic exposure (`meter`
in `bloom.wgsl`: 144 samples of log luminance, part of the way only, so
night stays night), an S-curve and a little saturation, vignette, dither.
It also draws the readout, the clock, the sliders, rain, snow and
lightning.

The look aims at painted animation backgrounds: few strong colours, warm
light against blue shade, distance shown by colour.

## Trees and seasons

**Trees** (`trees.rs`) are grown from a few numbers per species into
sticks and flattened balls of foliage, then voxelised like everything
else, so they cast shade and can be dug into. Oak (grown from a chosen
dome of twig ends back to a low forking trunk), camphor, birch, pine, fir
and three habits of bush, placed in height bands with a treeline near
185 m. Coarser rings grow the same tree from fewer shapes.

**The year** is one number, the month (`--month`, 0 = 1 January). The
world's data never changes with it: shaders decide what is drawn, what
casts shade and in what colour, from smooth curves in `common.wgsl`.
- Each patch of wood runs up to 0.6 months ahead or behind, and leaves
  differ within a tree.
- Leaves turn from September (birch yellow, oak rust, camphor red), fall
  October to mid-December, return mid-March to mid-May. Leaf cards are
  simply not drawn once their turn has come; distant crowns thin out.
- The foliage voxels thin the same way for rays (`leaf_gone`), so bare
  trees cast bare shadows. Chunks with foliage are meshed in two parts so
  the wood inside a crown exists when the leaves are gone.
- Grass dries and dies back to stubble; fallen leaves lie under the crowns
  they fell from (the mesher marks ground under a canopy); flowers come in
  April and May.
- The sun's course follows the date: up to 60 degrees and 12 hours at
  midsummer, 24 degrees and 9 hours at midwinter.

## Weather

`weather.rs` holds the state; the shaders draw it. One number runs from 0
(clear) to 1 (storm) and, with the temperature, decides everything else.

**Evolution.** Fronts pass every day or two of game time (a day is 8
minutes). Shares from a simulation of the rule: clear or fair 17 % of the
time in January and 53 % in July; rain or snow 46 % in January and 13 % in
July; thunder on about one summer afternoon in twenty. In the cold part of
the year a blizzard starts in about 15 % of four-day stretches and lasts
half a day to three days.

**Temperature**: about -2 C in January and 20 C in July at the lake,
colder at night under a clear sky, 6 degrees less per 100 m of height.
Rain and snow are told apart where you stand.

**Clouds** are a volume marched in `clouds` through a 64-cubed tileable
noise texture (`clouds.rs`): heaps, a broken layer, a closed deck, storm
towers. They are lit through their own depth, shadow the ground with the
same function, and are drawn only as far as the ground behind them. Rays
start at a per-pixel offset moved by the golden ratio each frame, which
the anti-aliasing averages.

**Rain and snow in the air** (`vs_fall` in `blit.wgsl`) are points fixed
in the world, not on the screen: three grids of cells (30 cm, 1 m,
3.7 m), up to two particles a cell, each grid falling and drifting at its
own speed. One instanced quad is drawn for each cell of the 16x16x16 block
round the camera; a hash of the cell says whether its particle exists and
where. Close flakes are six-armed stars. `shelter.rs` keeps a map of the
topmost solid thing in each 32 cm column within 10 m, so nothing falls
indoors and trees thin it out.

**Snow on the ground** is a depth per 30 m band of height (16 bands, up to
1 m). It builds while snow falls below freezing, faster in a blizzard, and
melts only above 0 C. The composite pass turns depth into cover (patches
first, steep faces last) and the mesh pass raises ground vertices by up to
60 cm. Where it can lie is traced: each lit point sends a ray up, leaning
a little into the wind and spread over some 20 degrees, and the last 64
answers are averaged. Nothing lies or gets wet under a roof;
less lies under a tree.

**Also**: wet ground, rings on the lake, lake ice from the
shallows inward, hoar frost, mist over low ground on cool mornings, fog,
sun rays in damp air, lightning with the cloud lit from inside.

## Water

**Lakes** stand at one level (56 m), over the columns where the generated
land lies lower (`terrain::lake_level`): there the open cells up to that
level are the lake, from the bed that was made for it up: full and still,
and a surface is drawn over them. A hole dug lower than that elsewhere is
dry, and so is a gallery dug under a lake's bed. The wet band along a
shore and the dim, rippled light of a lake's bed are by height, but only
on what the mesher marked as a lake's or its shore's (`mark_shore` in
chunk.rs), not on the walls of a dry pit. A lake takes whatever water
comes into its cells (a river ends there) and is never emptied or raised.
Where digging opens it to what is not the lake, its cells there become
sources: cells of running water that always hold what standing water
holds at their depth (`Sim::shore` in flow.rs). And the lake goes on into
the hole: a full cell of water under the lake's level beside a lake's
cell becomes the lake's own, no cell of water any more. So the hole fills
to the lake's level and no higher, as fast as the water runs in (a pit by
the shore, or a shaft joined to the lake's bed by 10 m of tunnel, a U,
within 2 s), and once full it is lake: nothing in it is simulated or
drawn as running water, the lake's surface is laid over it by the chunks
(made again a second and a half after the water reached the level), at
any distance, and one swims in it. When something is built, what it cuts
off from the lake is running water again, a pool that can be drained.

**Rivers** (`water.rs`) are a pure function of position, like the terrain.
Each 1024 m tile may have one hashed spring on a hillside. Its course is
the cheapest way to a lake over a 48 m grid (Dijkstra; a metre climbed
costs as much as 30 m of detour), smoothed and made to wander. The bed
only ever goes down, and is cut into the terrain by `base_height`, with a
low bank either side. Discharge grows with distance from the spring;
width, depth and speed follow from it and the slope by Manning's formula
(n = 0.08). Reaches steeper than about 1 in 10 are stepped into pools
1.6 m apart with falls between. Trees keep out of the bed, which is sand
where the water is slow and rock where it is fast.

**Running water** (`flow.rs`, a first version). Water is an amount, 0
to 1, in cells of 16 cm. Each tick a cell passes it on: down, as much as
the cell below takes; sideways, a fifth of the difference to each
neighbour holding less; up, what is over its fill when squeezed. On a
solid floor it goes instead towards the nearest place where the floor
ends, if there is one within 16 cells (found once per cell from the
voxels and kept), half of what is there each tick, so it follows the lowest line and does not spread in
a sheet. Less than 0.004 of a cell does not enter an empty cell, so a
film stops spreading and no water is lost at wet edges. A cell
asks only which of its six neighbours are solid, in the voxels as they
are (`chunk_mask` at 16 cm: boulders, trunks, edits). It moves
within 8 chunks (82 m) of the camera, at 240 ticks a second on a thread
of its own; out to 20 chunks the generated rivers' water stands still.
At the edge of the moving part a standing cell sends on what last ran
through it: a slow average (1.5 s) of its own flow when it last moved,
or, if it never has, the generated river's there; where that flow was
outward it takes as much. So a river runs wherever it enters the moving
part though its spring is out of reach (0.20 cells a tick reach the lake
against the spring's 0.24), and a diverted one stays diverted. Within
four columns of such a cell the edge is a bank. Water that leaves the moving
part or comes into a lake's cell is gone (not all water under the lakes'
level, as it used to be: it runs down a shaft or into a cave below it); a spring adds a fixed amount
each tick (315 l/s for the brook by the house). Beds have banks 40 cm above the generated water and no
boulders in them, so that cells of 16 cm can hold the stream. The top of a pond also evens out with
water up to 10 cells away, or a pool cannot pass on what a fall brings.
A tick looks only at the cells that are awake: one that passed nothing
on, beside neighbours whose amounts have not changed, sleeps until one
of them changes or gives it water (less than 0.00005 of a cell is not
passed on at all, or water at rest would never be at rest). A steady
stream never sleeps, so by the house nearly every cell is awake:
13 000 cells, 1.4 ms a tick.

**Drawing running water** (`Sim::volume`, `water_vol.wgsl`). Not a mesh:
ten times a second the simulation fills a volume of 512 x 128 x 512 cells
round the camera (82 m across; only its rows and slices that hold water
are sent to the graphics card)
with how far under the water's surface each cell is, half a unit per
cell, so that read between the cells (the GPU blends the eight nearest)
the surface is where the value passes one half, at any height and
without steps. A column's height is its top cell's, evened out with the
eight columns round it; the surface goes on one column beyond the water,
0.4 of a cell lower, so that it is the drawn ground that cuts the shore.
A fall of more than two cells is a curtain of cells from the lip down to
where it lands, which the shader frays into falling strands. A second
volume, half as fine, says what the water is like: its velocity (the
cells' speed, evened out over 80 cm, in the direction the surface
slopes down), how white (by that slope; and where a fall lands), how
much a fall. What is drawn is a box round each cell that holds a piece
of the surface; in each pixel of a box the ray is followed, 14 steps and
5 halvings, to where it enters the water, and that distance, the
velocity and the whiteness go into the water pass's picture as a lake's
do. It is steadied in time: the amount shown follows a cell's over two
thirds of a second, cells and falls rise into view and sink out of it
over 1.5 s, and the whole volume goes only four tenths of the way to its
new state with each update. Only the columns in the volume are worked
out: 17 to 23 ms an update, 4 ms of GPU time for the mesh pass at
1280 x 720 by the brook. In shading, running water is tinted by its
depth plus 45 cm and fades out over the last 5 cm at the shore; its foam
is the falls' pattern (the clouds' 3D noise), carried along the flow at
70 cm/s in two copies half a beat apart whose mix keeps its contrast;
a fall mirrors nothing, from where it begins to fall or its surface
stands steeper than 56 degrees. `KARST_WATER_LOG=1` prints its counts;
`--water TICKS` lets it run before a picture; `--dam CM` and
`--trench M` build and dig at the crosshair.

**Far rivers.** Beyond the volume a river is the generated one, in the
chunks' meshes (`chunk::water_mesh`, levels with cells up to 2.56 m):
its surface from `water::at`, its velocity, how much it is a fall (by
how steeply the surface drops along the flow) and how far across the
stream each vertex is. `fs_water` draws nothing beyond the water's edge,
so the stream is as wide at every level, and the vertex shader brings it
one cell of its ring nearer the camera, or it fought the coarse ground
for each pixel. From 30 m to 38 m (`water_far` in common.wgsl) each pixel
has either the simulated water or the generated river, more of the
second the further. From there on nothing on the water moves, and the
foam's grain fades as a pixel grows from 4 cm to 9 cm of it. A river
diverted by hand still shows in its generated bed beyond 38 m.

**Drawing it.** Water is part of the chunks. Each chunk's mesh ends with
the triangles of the water's surface in it (`chunk::water_mesh`): one quad
per column whose cell just under the water's height is not solid, or
whose neighbour's is not, so the surface reaches one cell into the shore
and the ground's own smooth mesh cuts the waterline. They are drawn in a
pass of their own after the ground, against the same depth buffer, into
a picture that holds for each pixel the distance to the water, its
velocity and how far across a stream it is. The lighting and shading
passes read that picture where they used to intersect a plane; the
surface's slope comes from neighbouring pixels. Ripples are carried by
the flow (drawn twice, half a beat apart, cross-faded); foam appears
where the mesh says the water is white, patterned by the clouds' 3D
noise (carried by the stream, sliding down a fall) and shaded as relief
by a second look-up towards the sun. `fs_water` cuts falling holes in a
fall's outer sheets and dissolves all three towards the foot. Mirror rays and the view of
the bare voxels still use the lakes' level as a plane.

## Night sky

`sky.rs` works out, from the date and hour alone, the orientation of the
star sphere (three axes as world directions), the moon's direction, phase
and size, and the strength of tonight's meteor shower. `night_sky` in
`materials.wgsl` draws it.

- **Stars**: the sphere is cut into the squares of a cube map, evened out
  by an arctangent; each square holds one star or none. Three layers (a
  few hundred bright, thousands faint, a dust that thickens in the Milky
  Way). A star is a Gaussian spot at least 1.7 pixels across.
- **Milky Way**: a band about a fixed pole, brighter and warmer toward its
  heart, mottled and riven with the clouds' noise.
- **Rotation**: about a pole 48 degrees up, once a day plus once a year.
- **Moon**: a 29.53-day cycle on a path tilted 5.14 degrees to the sun's,
  with the crossing points going round in 1000 days, so its course differs
  from month to month and year to year. It is shaded as a sphere lit from
  the sun's direction, with earthshine on the dark part, drawn at four
  times true size. Moonlight on the ground goes by the phase.
- **Meteors**: time is cut into two-second slots, each with a small chance
  of one meteor on a great circle; size follows a steep power law. Two
  showers a year (best nights 12 August and 14 December) raise the rate
  from about one in three minutes to one in eight seconds, with paths
  radiating from one point.
- On a moonless night the sky lights the ground with twelve times what it
  shows (`STARLIGHT`), so the land keeps its shapes and the sky stays dark.

## Editing, saving, walking

Edits are an ordered log of shapes (`edits.rs`) with an index by 20 m
columns; an edit swallowed whole by a later one is dropped. They are
applied at every level, so a crater shows from far away. A click rebuilds
the touched chunks of all rings in 24 to 31 ms and shortens lighting
history for under a second. A save is the log: 18 bytes an edit, checked
on load, written beside the old file and swapped in.

Walking (`walk.rs`) is gravity, collision, steps up to 44 cm, jumping and
swimming, tested against the same voxels that are drawn, at most 8 cm a
move.

## Felling trees

A tree is a list of shapes, most of them sticks, and that list is what is
reasoned on: no voxel is looked at to know what holds to what.

**What comes away** (`felled.rs`). After a dig, each tree in reach is
looked at as it is at its finest (4 cm cells). A stick is *cut through*
where its whole section is dug away (its axis and two rings of points
round it, every 2 cm along it); what is left of it are parts. Two parts
hold together when their axes come within their radii of each other at a
place that is not dug away. The sets of parts that hold to nothing under
the ground come away, each as a *piece*, with the foliage nearest to its
wood; a notch, or a hole built full again, frees nothing. A tree as it
grows has no gaps: every stick starts on the wood it grows from (the rule
at the top of `trees.rs`, checked by `every_stick_holds_to_the_ground`).
Should a gap come back, the joints a whole tree would need in order to
hold are found once per tree and count as wood, so that only a cut parts
it. A hole through the trunk can also cut off a bough that grows from
inside it: that bough comes away as a piece of its own. Telling takes 4 to
9 ms for a big oak. Pieces under 3 kg (twigs, leaves) are not followed:
they go.

**The record.** A cut tree has a record, found by the tree's number (its
layer and grid cell): its pieces, each the shapes it is made of (stretches
of sticks where they were cut), a state and a pose. The generator asks it
for every tree it grows, at every level: what still stands is made as
before, a piece that *lies* is made where its pose puts it, a piece that
is *moving* or *gone* is left out. A coarser level grows the same tree
with fewer shapes: a stick that is also a fine one is divided as that one
is, any other shape goes with the fine stick nearest it. A stick lying on
its side is still a stick (sawn off flat where it was cut: three shapes
were added for that, see `STICK_FROM`). A ball of foliage turned over
becomes the upright ball as wide and high as it then is. So a tree at
rest is voxels again: lit, casting shadow, walked on, dug into.

**The fall** (`fall.rs`). The piece's mesh is made by the chunk mesher,
for the chunks it stands in with nothing else in them (0.26 s on other
threads for an 11 ton oak: 198 chunks, 0.46 M triangles; 6 ms to take
in). Then the generator is told to leave it out, the chunks are made
again, and the mesh is drawn in their place: the instance of a loose mesh
carries the number of a pose, and `vs` in mesh.wgsl turns and moves it
(4.26 ms for the mesh pass before, 4.23 after, at the start view: no
cost). It falls as one rigid body in Rapier: its sticks capsules, its
foliage weight that touches nothing. It comes down on the ground as
generated, on the trunks of the trees around and what is left of its own,
on boulders and the house. At rest (slower than 8 cm/s for 0.8 s, or
asleep, or after 30 s) the record takes its pose, the chunks it lies in
are made, and the mesh goes when they are there.

**Its look while it falls.** The textures are drawn from the position of
each point, so a moving piece's bark and leaves slid through it and
blurred. Where the piece grew is its *reference position*, and the pose
already leads back to it: each pixel of a piece carries the pose's number
(bits 19 to 22 of the G-buffer's info, free until now), and the shading
pass draws its textures, relief and finer detail at the point the pose
leads back to, then turns the relief as the piece is turned (`Body` in
common.wgsl): so a texture with a direction, such as the bark's furrows
that run up the trunk, still runs along the trunk as it falls. (Snow and
frost are not of the piece: they still settle on what faces up now.) No
memory is added for it: the poses of this frame and the last are in the
frame's parameters (2 x 16 x 48 bytes). The light and the anti-aliasing
look a moving point's history up where that point of the piece was last
frame, so the rest of the picture keeps its own: until now the light was
said to change on every frame of a fall, which kept six frames of history
for the whole picture and blurred all of it. Where a piece is, or was a
frame ago, the anti-aliasing takes no history that is not the same point
(the trees behind a falling crown took theirs from its leaves, and it
left trails), a check made only while something falls. At the start
view, with nothing falling (A B B A, four runs each), the passes took
trace 4.27 / 4.32 ms, shade 2.35 / 2.40 ms and mesh 4.24 / 4.21 ms
before / after: no difference beyond the noise.

**And at rest.** A piece at rest is voxels again, made where it lies, and
voxels are textured where they are: lying, a trunk's furrows ran up, across
it. So a piece at rest keeps its pose for the textures too. The first time
the generator makes it, it is given a number (`felled::rest_number`, up to
8176; past that its textures are the world's). The mesher marks each tree
vertex nearest to a shape of such a piece with that piece's place in a
list of the chunk's own (`tag_rests`, up to 8 pieces a chunk), in the
spare number of the vertex's normal, which only ground, grass and water
use; the list goes in a buffer by the chunk's slot (4 bytes x 8 a slot).
The mesh pass turns the mark into the piece's number, draws the
patterns of its foliage (which bits of a crown are cut away, which leaves
have fallen, its season) where it grew, and writes the number
in the G-buffer's grass weight, which a tree has not (as the bits of a
negative half float: as its value, only numbers up to 2048 were exact). The shading and
lighting passes find its pose in a table of them, written each frame from
the camera (48 bytes a piece: 384 KB for all), and draw it as they draw a piece on its way
down. Its leaves stay as they were too: the mesher makes the leaf cards of
its twigs and masses of foliage where they grew and brings them to where
they lie by the pose, and chooses and turns the sprigs over its crowns
where it grew (`Rests` in chunk.rs); before, they were chosen again from
where they lay and turned towards the sky. Nothing is added to a vertex or
a voxel. What the weather leaves
(snow, frost, rain), the wind and the light are the world's, as before.
At the start view, with nothing felled (A B B A, four runs each): mesh
4.22 / 4.30 ms, shade 2.42 / 2.47 ms, trace 4.36 / 4.34 ms, before /
after, with the untouched blur pass 0.03 ms apart between the two; the
load took 15.5 s either way. The lists by slot are 5.2 MB of GPU memory
(8 numbers of 4 bytes for each of 163 840 slots), whether anything is
felled or not.

Two things stand in for what is not modelled yet. A tree sawn straight
through stands on its stump (its weight is over the cut): a piece that
stands on a cut end is drawn sideways, the way its weight hangs, by a
fifth of its weight until it leans 14 degrees. And nothing standing
breaks: so only wood thick enough for the falling weight stops it (radius
at least 1.6 cm times the cube root of the kilograms), or an oak hangs in
its neighbour's twigs.

A save holds the cut trees after the edits (`FELL`, then for each its
number and pieces; whole shapes as runs of numbers): 101 bytes for the
oak above. What is on its way down is brought to rest before saving.

## Keeping the picture steady

Most of the work in a renderer that traces one sample a pixel is stopping
it from flickering. What is in place, each measured when it went in
(`--dump`, below):

- Half-resolution lighting is reprojected and upsampled at the exact pixel
  each sample was taken at; standing still, each lighting pixel keeps its
  own history untouched.
- Leaves and twigs are thinner than a lighting pixel: leaves take the
  history of nearby leaves facing the sun the same way, thin wood that of
  wood close by.
- Standing still, the picture becomes the plain average of all frames
  since the camera stopped; history outside one frame's range is eased in,
  not cut. Unsteady pixels in a November wood: 1.38 % to 0.08 %.
- Mirror rays go through a new random point of a soft spot each frame, so
  the lake looks the same walking and standing.
- Lightning: during a flash the anti-aliasing takes half of each new frame
  and the exposure meter stands still.
- Where snow lies is an average of 64 rays per lighting pixel, because one
  ray is all or nothing. Frame-to-frame change under bare trees: 0.78 of
  255 with the ray and without.
- Stars are never smaller than a pixel. A moonless night changes by 2.9 of
  255 a frame with them and 3.0 without (the grain of a dark picture).

Method: `--moving N --settle M --dump DIR` saves the last frames of a
headless run and the spread of each pixel over them is the flicker;
`--freeze` stops the clock, `--strafe` and `--turn` move the camera.

## Cost

One view on the development machine, a summer afternoon above the lake,
window about 1270x720: 66 frames a second; mesh pass 6.4 ms, lighting
7.7 ms (trace 3.2, blur 0.5, shade 3.9, bloom 0.2), display 0.1 ms;
13.6 M triangles drawn of 65 M loaded; 1010 MB of GPU memory.

| what | cost |
|---|---|
| clouds, shading pass | 1.6 ms clear, 2.4 fair, 2.8 overcast, up to 5.4 inside the layer |
| rain, snow, blizzard in the air | 0.2 ms (0.1 dry) |
| the ray into the weather | 0.2 to 0.8 ms of tracing while anything falls, lies or is wet |
| night sky | 0.1 ms with the whole sky in view |
| temporal anti-aliasing | 0.35 ms |
| mesh pass in a wood | 5.4 ms (9.9 before foliage masses were coarsened) |
| a dig or a block | 24 to 31 ms to rebuild all rings |
| water surfaces | 3.5 M triangles and 45 MB at the default view distance; no measurable time |
| `--ring 16` | a quarter of the memory and load time, fine detail to 12 m |

Tried and dropped for no measured gain: low-discrepancy sequences for the
lighting rays, coarser voxels for bounce rays, link-time optimisation.

## Source map

| file | what it holds |
|---|---|
| `src/lib.rs` | the program: window, input, settings, headless modes, the frame's parameters |
| `src/main.rs`, `src/bin/` | two `main`s of a few lines: the world and the `viewer` |
| `src/terrain.rs` | the generator |
| `src/trees.rs` | species and how they grow |
| `src/chunk.rs` | a chunk: occupancy, exposed voxels, 64-tree, mesh; picking |
| `src/shapes_gpu.rs`, `shaders/shapes.wgsl` | applying shapes to chunks on the GPU |
| `src/stream.rs` | rings, worker threads, GPU pools, the draw list |
| `src/edits.rs` | the edit log and its index |
| `src/felled.rs` | trees that were cut: what came away, where it lies; the generator asks it |
| `src/fall.rs` | pieces on their way down: their meshes, the physics, coming to rest |
| `src/occlusion.rs`, `shaders/occlusion.wgsl` | occlusion culling |
| `src/walk.rs` | walking and collision |
| `src/weather.rs` | the weather's state and rules; the scripts of the README's animations |
| `src/clouds.rs`, `src/detail.rs` | noise textures made at start-up |
| `src/shelter.rs` | the map of cover round the camera |
| `src/water.rs` | rivers: springs, courses, beds, and where the water's surface stands |
| `src/sky.rs` | stars' rotation, moon, meteor showers |
| `src/showcase.rs` | the viewer's lawn: one plot per material and per tree |
| `src/gpu.rs` | wgpu: pipelines, buffers, passes, timing |
| `shaders/common.wgsl` | the frame's parameters and the season curves, prepended to every shader |
| `shaders/mesh.wgsl` | meshes to G-buffer; sprigs, blades, snow displacement |
| `shaders/lighting_core.wgsl` | traversal of rings, chunk grid and trees |
| `shaders/materials.wgsl` | materials, sky, clouds, night sky |
| `shaders/light_pass.wgsl` | camera rays (voxel view), the lighting rays, history |
| `shaders/denoise.wgsl`, `composite.wgsl`, `bloom.wgsl` | blur; shading and anti-aliasing; exposure and bloom |
| `shaders/blit.wgsl` | display, readout, clock and sliders, rain and snow |
| `tests/render.rs`, `tests/ref/` | picture tests and their stored pictures |

## Running, options, tests, tools

```
cargo run --release                 # the world (or ./karst.sh, karst.cmd)
cargo run --release --bin viewer    # every material and tree, one at a time (tools/viewer.sh)
cargo test --release                # 47 unit tests, no GPU needed
cargo test --release -- --ignored   # 2 picture tests against tests/ref (UPDATE_REF=1 stores new ones)
```

The viewer is the same program with another scene (`showcase.rs`): a flat
lawn with one plot per sample, built, meshed and lit like the world. A
list down the left chooses the sample (it scrolls when it is longer than
the window: wheel, or drag its bar); the wheel elsewhere zooms; the right
button held turns the camera round the sample; PageDown / PageUp step
through the list. The DATE slider, `M` / `L` or the list's PLAY THE YEAR
(twelve months in 40 seconds) show a tree through the seasons. To add a
sample, add a line to `MATERIALS` or `TREES` in `showcase.rs`. `--plot N`
starts at sample N and `--orbit " metres,yaw,pitch"` sets the view; both
work with `--screenshot`.

Keys beyond those in the README: arrows place the sun by hand; `G` wind;
`T` pause time (paused and still, the picture refines); `N` denoiser; `B`
bounces 0 to 3; `X` detail textures; `Z` sharpening; `F3` `F4` `F6`
parallax grass, contact shadows, glossy reflections; `F7` lighting
resolution; `F8` settled-pixel skipping; `F10` show skipped pixels; `F11`
anti-aliasing (off: FXAA); `F12` automatic exposure.

| option | meaning |
|---|---|
| `--base 0\|1\|2` | finest cell 1, 4 or 16 cm (default 1 cm) |
| `--ring 16\|32\|64`, `--rings N` | ring width in chunks, number of rings |
| `--fine-ring 16\|32\|64` | width of the finest ring alone (default 16 with 1 cm cells) |
| `--cam " x,y,z,yaw,pitch"` | start in metres, `y` above the ground there, angles in radians |
| `--tod H`, `--month M`, `--sun az,el` | hour, time of year, or the sun by hand |
| `--weather W`, `--temp C` | hold the weather (0 to 1) and the lake's temperature |
| `--voxels` | the earlier 1 cm ray-traced demo, no mesh |
| `--cpu-gen`, `--no-occlusion`, `--features BITS` | switches for measuring |
| `--fly-mode` | start flying |

Headless: `--screenshot out.png` with `--width --height --spp N`, or
`--moving N` frames of a moving camera (prints GPU time per pass) with
`--settle --hold --freeze --strafe --turn --dump --dump-last`. For
pictures: `--flash --mist --fog --rays --ui --voxel-view --dig N --radius
--build --smiley CM`. `--fell S` cuts the tree nearest the camera (or
nearest `--fell-at " x,z"`) through, `--fell-height` cm up, and gives it S
seconds to fall before the picture (`--fell rest`: until it lies);
`--fell-save FILE` then saves and loads again; `--fell-film DIR --frames N`
goes on from there with the camera still and writes a picture every
thirtieth of a second of the fall; with `FELL_TRACE` set, the
fall is printed every quarter second. `--river-map out.png`
draws the rivers of the region at 8 m a pixel and lists them. `--film seasons|weather|day --dump DIR --frames N
--sub K` renders a scripted animation (`Weather::film`).

`tools/readme-media.sh` makes the README's animations and stills with
those options and ffmpeg.

## Known limits

- **Felled trees**: a piece falls whole (nothing breaks, on it or under
  it), and falls on the generated ground: a hole dug under it is not
  fallen into, a block built there is gone through. While it falls it
  casts no shadow and is lit as if alone; there is a small change of
  shape when it comes to rest and becomes voxels. A piece at rest that is
  dug into does not fall again, nor does one whose support is cut. It does
  not push the walker, float, or mind the season lying down (it leafs
  each spring). Only trees: a rock overhang or a wall cut loose stays.

- **Shadow detail is one voxel**: 4 cm near you, coarser with distance, so
  far slopes catch the first sun slightly late and block edges look
  stepped up close.
- **Lighting lags** fast changes by a few frames, and newly revealed areas
  are soft for a moment. At half resolution thin things settle after fast
  motion.
- **Ring seams** are covered by skirts, which can show as shards at very
  sharp lips. Stitching (Transvoxel) would be the fix.
- **Sharp edges only for built blocks**, on the grid.
- **Water**: running water is thin and slow for a stream (it spreads
  like syrup, having no momentum), is drawn as plain faces lifted to at
  least half a cell, and exists only within 205 m. Leaving and coming
  back puts the generated rivers' water there again. Walking does not
  know it. A hole opened to a lake fills only while it is within the
  205 m, and where the lake has gone is not saved with the edits: a
  flooded hole fills again when it is next come to. The walls of a hole dug in the
  land and flooded from a lake do not get a lake bed's light. Rivers do
  not join. Under the surface the camera sees no water,
  and a mirror shows lakes but not rivers.
- **Snow and ice are drawn, not built**: you walk at the old ground level
  through deep snow. The lake's ice does carry you (walk.rs works out
  where it is frozen as the shader does, less the noise that makes the
  edge of the ice wander: at the very edge you may go through ice that is
  drawn). Running water freezes all at once, when the lakes are frozen
  0.16 of the way (about -1 C): the simulation stands still, so springs
  give nothing and nothing runs until it thaws, it is drawn as ice, and
  it carries you where it is drawn (within 41 m; farther off the
  generated rivers are drawn frozen but are not there to walk on, as
  they are not when they run). The ground is raised by
  height alone, also under cover where no snow is then drawn. Twigs,
  boughs and crowns are not tested for cover.
- **Rain and snow in the air** know cover only within 10 m of the camera.
- **The night sky's sun and the drawn sun differ slightly**: the drawn one
  keeps a simpler course, so the moon's lit side can be a little off at
  dusk. No eclipses. With the clock running, stars are drawn slightly long
  by the anti-aliasing.
- **Generation and meshing** are mostly on the CPU.
- **Memory**: about 1 GB of GPU memory at the default view distance.
