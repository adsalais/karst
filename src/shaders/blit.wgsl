// Shows the final image: tonemap, anti-alias edges, vignette, crosshair.

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var gpos: texture_2d<f32>;   // each pixel's surface, from the camera (cm); w < 0: sky
@group(0) @binding(3) var<storage, read> shelter: array<f32>;   // where no rain falls: see `sheltered`
@group(0) @binding(4) var<storage, read> menu: array<f32>;      // the viewer's list of samples: see `menu_panel`

// 3x5 pixel font: digits, A-Z, ". : space / -". 15 bits per glyph, top row first.
const FONT: array<u32, 41> = array<u32, 41>(31599u, 11415u, 29671u, 29647u, 23497u, 31183u, 31215u, 29257u, 31727u, 31695u, 11245u, 27566u, 14627u, 27502u, 31143u, 31140u, 14699u, 23533u, 29847u, 4714u, 23469u, 18727u, 24557u, 27501u, 11114u, 27556u, 11123u, 27565u, 14478u, 29842u, 23407u, 23402u, 23549u, 23213u, 23186u, 29351u, 2u, 1040u, 0u, 4772u, 448u);

// The readout in the top-left corner: 10 lines of 20 characters, stored after
// the image in the work buffer. Returns 1 on a glyph pixel, 0 on the panel
// behind it, -1 outside.
fn overlay(x0: u32, y: u32) -> f32 {
    let at = 3u * params.width * params.height;
    let first = accum[at];
    if (first.x < 0.0) {
        return -1.0;
    }
    let sc = max(params.height / 360u, 1u);
    let m = 6u * sc;
    // (To the right of the viewer's list, where there is one.)
    let aside = select(0u, MENU_WIDTH * sc, menu[0] > 0.5);
    if (x0 < m + aside || y < m) {
        return -1.0;
    }
    let x = x0 - aside;
    let col = (x - m) / (4u * sc);
    let row = (y - m) / (7u * sc);
    if (col >= 20u || row >= 11u) {
        return -1.0;
    }
    let k = row * 20u + col;
    let code = u32(accum[at + k / 4u][k % 4u]);
    let gx = ((x - m) % (4u * sc)) / sc;
    let gy = ((y - m) % (7u * sc)) / sc;
    if (gx < 3u && gy < 5u && code < 41u && ((FONT[code] >> (14u - (gy * 3u + gx))) & 1u) == 1u) {
        return 1.0;
    }
    return 0.0;
}

// The viewer's list of samples, a panel down the left of the window: up to
// 64 lines of 16 characters, with a scroll bar when they do not all fit.
// lib.rs lays it out and reads the mouse (`Menu`), with the same measures
// (gpu.rs, `MENU_WIDTH` and the rest). Returns 1 on lettering, 0.55 on a
// heading's lettering and on the scroll bar, 0.3 behind the chosen line,
// 0.12 behind the line under the mouse, 0 on the panel, -1 outside.
const MENU_ROWS: u32 = 64u;
const MENU_COLS: u32 = 16u;
const MENU_WIDTH: u32 = 76u;
const MENU_TOP: u32 = 8u;
const MENU_LINE: u32 = 9u;
const MENU_LEFT: u32 = 5u;
fn menu_panel(x: u32, y: u32) -> f32 {
    if (menu[0] < 0.5) {
        return -1.0;
    }
    let sc = max(params.height / 360u, 1u);
    if (x >= MENU_WIDTH * sc) {
        return -1.0;
    }
    if (x >= (MENU_WIDTH - 1u) * sc) {
        return 0.3; // the panel's edge
    }
    // The scroll bar: a track, and on it the part of the list in view.
    if (menu[4] < 1.0 && x >= 71u * sc && x < 74u * sc) {
        let along = f32(y) / f32(params.height);
        return select(0.08, 0.55, along >= menu[3] && along < menu[3] + menu[4]);
    }
    if (y < MENU_TOP * sc) {
        return 0.0;
    }
    let row = (y - MENU_TOP * sc) / (MENU_LINE * sc);
    if (row >= u32(menu[1])) {
        return 0.0;
    }
    let heading = menu[8u + MENU_ROWS * MENU_COLS + row] > 0.5;
    var back = 0.0;
    if (f32(row) == menu[2]) {
        back = 0.3;
    } else if (f32(row) == menu[5] && !heading) {
        back = 0.12;
    }
    let gy = ((y - MENU_TOP * sc) % (MENU_LINE * sc)) / sc;
    if (x < MENU_LEFT * sc || gy < 2u || gy >= 7u) {
        return back;
    }
    let col = (x - MENU_LEFT * sc) / (4u * sc);
    let gx = ((x - MENU_LEFT * sc) % (4u * sc)) / sc;
    if (col >= MENU_COLS || gx >= 3u) {
        return back;
    }
    let code = u32(menu[8u + row * MENU_COLS + col]);
    if (code < 41u && ((FONT[code] >> (14u - ((gy - 2u) * 3u + gx))) & 1u) == 1u) {
        return select(1.0, 0.55, heading);
    }
    return back;
}

// Is (x, y), counted from the top-left corner of a glyph drawn `sc` pixels
// to the dot, on that glyph?
fn glyph(code: u32, x: i32, y: i32, sc: i32) -> bool {
    if (x < 0 || y < 0 || x >= 3 * sc || y >= 5 * sc || code >= 41u) {
        return false;
    }
    return ((FONT[code] >> u32(14 - ((y / sc) * 3 + x / sc))) & 1u) == 1u;
}

// A line of up to six characters with its top-left corner at the origin.
fn word(codes: array<u32, 6>, x: i32, y: i32, sc: i32) -> bool {
    if (x < 0 || x >= 24 * sc) {
        return false;
    }
    let k = x / (4 * sc);
    var c = codes;
    return glyph(c[k], x - k * 4 * sc, y, sc);
}

const MONTHS: array<u32, 36> = array<u32, 36>(19u, 10u, 23u, 15u, 14u, 11u, 22u, 10u, 27u, 10u, 25u, 27u, 22u, 10u, 34u, 19u, 30u, 23u,
                                               19u, 30u, 21u, 10u, 30u, 16u, 28u, 14u, 25u, 24u, 12u, 29u, 23u, 24u, 31u, 13u, 14u, 12u);

// CLEAR FAIR CLOUDY GREY SHOWER RAIN STORM SNOW FLURRY FOG (the order of weather::NAMES).
const WEATHER_WORDS: array<u32, 60> = array<u32, 60>(
    38u, 12u, 21u, 14u, 10u, 27u,  38u, 38u, 15u, 10u, 18u, 27u,  12u, 21u, 24u, 30u, 13u, 34u,  38u, 38u, 16u, 27u, 14u, 34u,  28u, 17u, 24u, 32u, 14u, 27u,
    38u, 38u, 27u, 10u, 18u, 23u,  38u, 28u, 29u, 24u, 27u, 22u,  38u, 38u, 28u, 23u, 24u, 32u,  15u, 21u, 30u, 27u, 27u, 34u,  38u, 38u, 38u, 15u, 24u, 16u);

// The clock and calendar in the top-right corner, with the temperature
// where the camera stands and the weather in a word under them, and (while
// the mouse is free) four sliders at the bottom: time of day, by minutes,
// date, by days, the weather from clear to storm, and the temperature at
// the lake from -25 to 40 C. Returns 1 on lettering and knobs, 0.5 on a slider's track, 0 on
// the panel behind them, -1 outside. The sliders' places are also in
// `slider_at` in main.rs, which reads the mouse.
fn clock(xu: u32, yu: u32) -> f32 {
    let x = i32(xu);
    let y = i32(yu);
    let w = i32(params.width);
    let h = i32(params.height);
    let sc = max(h / 360, 1);
    let month = params.season.x;
    let mi = u32(month) % 12u;
    let day = u32(fract(month) * 30.0 + 0.01) + 1u;
    let hour = params.season.w;
    let minutes = u32(max(hour, 0.0) * 60.0 + 0.5) % 1440u;
    // Clock, calendar, temperature, weather: four lines.
    let s2 = 2 * sc;
    let left = w - 6 * sc - 24 * s2;
    let top = 6 * sc;
    if (x >= left - 8 * s2 - 2 * sc && x < w - 4 * sc && y >= top - 2 * sc && y < top + 27 * s2) {
        if (params.wx6.y > 9.5) {
            // BLIZZARD: eight letters, two more than the panel is wide. It starts further left.
            if (x < left - 2 * sc && (y < top + 21 * s2 - sc || x < left - 8 * s2 - 2 * sc)) {
                return -1.0;
            }
        } else if (x < left - 2 * sc) {
            return -1.0;
        }
        var time = array<u32, 6>(38u, minutes / 600u, (minutes / 60u) % 10u, 37u, (minutes % 60u) / 10u, minutes % 10u);
        if (hour < 0.0) {
            time = array<u32, 6>(38u, 38u, 38u, 38u, 38u, 38u);
        }
        let date = array<u32, 6>(day / 10u, day % 10u, 38u, MONTHS[mi * 3u], MONTHS[mi * 3u + 1u], MONTHS[mi * 3u + 2u]);
        // (The temperature at the camera's own height: it is colder up a mountain.)
        let deg = i32(round(temp_at(-params.sun_dir.w)));
        let mag = u32(abs(deg));
        var temp = array<u32, 6>(38u, 38u, select(38u, 40u, deg < 0), mag / 10u, mag % 10u, 12u);
        if (mag < 10u) {
            temp = array<u32, 6>(38u, 38u, 38u, select(38u, 40u, deg < 0), mag, 12u);
        }
        let wi = min(u32(params.wx6.y + 0.5), 9u) * 6u;   // (the eleventh word, BLIZZARD, is drawn by itself below)
        let sky = array<u32, 6>(WEATHER_WORDS[wi], WEATHER_WORDS[wi + 1u], WEATHER_WORDS[wi + 2u], WEATHER_WORDS[wi + 3u], WEATHER_WORDS[wi + 4u], WEATHER_WORDS[wi + 5u]);
        return select(0.0, 1.0, word(time, x - left, y - top, s2) || word(date, x - left, y - top - 7 * s2, s2)
            || word(temp, x - left, y - top - 14 * s2, s2)
            || (params.wx6.y <= 9.5 && word(sky, x - left, y - top - 21 * s2, s2))
            || (params.wx6.y > 9.5 && (word(array<u32, 6>(11u, 21u, 18u, 35u, 35u, 10u), x - left + 8 * s2, y - top - 21 * s2, s2)
                || word(array<u32, 6>(27u, 13u, 38u, 38u, 38u, 38u), x - left - 16 * s2, y - top - 21 * s2, s2))));
    }
    if ((params.gamma_correct & 32u) == 0u) {
        return -1.0;
    }
    let x0 = w / 5;
    let x1 = (w * 4) / 5;
    if (x < x0 - 34 * sc || x >= x1 + 8 * sc || y < h - 64 * sc || y >= h - 6 * sc) {
        return -1.0;
    }
    for (var k = 0; k < 4; k++) {
        let ty = h - (14 + 14 * k) * sc;
        var name = array<u32, 6>(29u, 18u, 22u, 14u, 38u, 38u);   // TIME
        if (k == 1) {
            name = array<u32, 6>(13u, 10u, 29u, 14u, 38u, 38u);   // DATE
        }
        if (k == 2) {
            name = array<u32, 6>(32u, 14u, 10u, 29u, 17u, 14u);   // WEATHE(R)
            if (glyph(27u, x - (x0 - 6 * sc), y - (ty - 2 * sc), sc)) {
                return 1.0;
            }
        }
        if (k == 3) {
            name = array<u32, 6>(29u, 14u, 22u, 25u, 38u, 38u);   // TEMP
        }
        if (word(name, x - (x0 - 30 * sc), y - (ty - 2 * sc), sc)) {
            return 1.0;
        }
        var along = select(f32(minutes) / 1440.0, month / 12.0, k == 1);
        if (k == 0 && hour < 0.0) {
            // The sun is placed by hand (as it is when the program starts):
            // the knob waits where the clock would start from (17.2 h in
            // lib.rs). Hidden, the slider looked as if it were missing.
            along = 17.2 / 24.0;
        }
        if (k == 2) {
            along = clamp(params.wx6.x, 0.0, 1.0);
        }
        if (k == 3) {
            along = clamp((params.wx1.x + 25.0) / 65.0, 0.0, 1.0);   // -25 to 40 C: TEMP_LO, TEMP_HI in lib.rs
        }
        let knob = x0 + i32(along * f32(x1 - x0));
        if (abs(x - knob) <= sc && abs(y - ty) <= 4 * sc ) {
            return 1.0;
        }
        if (x >= x0 && x <= x1) {
            // The track, with a tick every three hours or every month.
            // (Weather: every tenth. Temperature: every 5 degrees.)
            let parts = array<i32, 4>(8, 12, 10, 13)[k];
            let tick = (x - x0) * parts % (x1 - x0) < parts;
            if (abs(y - ty) < max(sc / 2, 1) || (tick && abs(y - ty) <= 2 * sc)) {
                return 0.5;
            }
        }
    }
    return 0.0;
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

const SATURATION: f32 = 1.15;
const CONTRAST: f32 = 0.35;
const SHARPEN: f32 = 0.35;    // 0 = none; how far a pixel is pushed from its neighbours' average

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Tonemapped colour of one pixel. The image is the third section of the
// lighting pass's work buffer.
fn px(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    let a = accum[image_base(0u) + u32(q.y) * params.width + u32(q.x)];
    return aces(a.rgb / max(a.w, 1.0) * params.exposure * accum[exposure_cell()].x);
}

// Bilinear sample at a fractional pixel position.
fn tex(p: vec2<f32>) -> vec3<f32> {
    let b = floor(p - 0.5);
    let f = p - 0.5 - b;
    let i = vec2<i32>(b);
    return mix(mix(px(i), px(i + vec2<i32>(1, 0)), f.x), mix(px(i + vec2<i32>(0, 1)), px(i + vec2<i32>(1, 1)), f.x), f.y);
}

// Linear (not tonemapped) colour of one pixel.
fn raw(p: vec2<i32>) -> vec3<f32> {
    let q = clamp(p, vec2<i32>(0), vec2<i32>(i32(params.width) - 1, i32(params.height) - 1));
    let a = accum[image_base(0u) + u32(q.y) * params.width + u32(q.x)];
    return a.rgb / max(a.w, 1.0) * params.exposure * accum[exposure_cell()].x;
}

// Bloom: the blurred glow of very bright light, computed at quarter resolution
// by the lighting shader and stored after the readout text. Sampled smoothly.
fn bloom_px(q: vec2<i32>) -> vec3<f32> {
    let bd = vec2<i32>(i32((params.width + 3u) / 4u), i32((params.height + 3u) / 4u));
    let c = clamp(q, vec2<i32>(0), bd - 1);
    return accum[3u * params.width * params.height + 55u + u32(c.y * bd.x + c.x)].rgb;
}

fn bloom(fc: vec2<f32>) -> vec3<f32> {
    let p = fc / 4.0 - 0.5;
    let b = floor(p);
    let f = p - b;
    let i = vec2<i32>(b);
    return mix(mix(bloom_px(i), bloom_px(i + vec2<i32>(1, 0)), f.x), mix(bloom_px(i + vec2<i32>(0, 1)), bloom_px(i + vec2<i32>(1, 1)), f.x), f.y);
}

// ------------------------------------------------ rain, snow, lightning ---
// What falls through the air, and the stroke of lightning, are drawn here,
// over the finished picture, and not into it: they change completely from
// one frame to the next, and the anti-aliasing (which blends each frame
// with the ones before) would smear rain into a grey veil and hold a flash
// for a second. They are meant to flicker; nothing else in the weather is.

fn hash21(p: vec2<f32>) -> f32 {
    let q = vec2<u32>(vec2<i32>(floor(p)));
    return f32(pcg(q.x ^ pcg(q.y)) & 0xffffu) / 65535.0;
}

// The direction through a point of the screen (pixels), as the camera stands.
fn view_dir(fc: vec2<f32>) -> vec3<f32> {
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let uv = vec2<f32>(fc.x / res.x * 2.0 - 1.0, 1.0 - fc.y / res.y * 2.0);
    let tf = params.cam_fwd.w;
    return normalize(params.cam_fwd.xyz + params.cam_right.xyz * uv.x * tf * (res.x / res.y) + params.cam_up.xyz * uv.y * tf);
}

// How much of a drop or flake at this point (cm, from the camera) is to be
// seen: 0 under a roof, and under a tree fewer of them. By the map
// shelter.rs keeps for each 32 cm column within 10 m: the height of the
// topmost solid thing that is not a tree, and how much tree is overhead (0
// to 1). `own` is the particle's own number, 0 to 1: under a tree each
// one is left out or not by it, so they thin out and none is cut by a
// line. Further off nothing is known and all are seen (what stands in
// front still hides them: see `scene` below).
const SHELTER_N: i32 = 64;
const SHELTER_COL: f32 = 32.0;
fn unsheltered(rel: vec3<f32>, own: f32) -> f32 {
    if (max(abs(rel.x), abs(rel.z)) > (f32(SHELTER_N / 2) - 1.5) * SHELTER_COL) {
        return 1.0;
    }
    let ring = params.rings[0];
    let whole = ring.origin * (64 * i32(ring.cell));        // whole cm, exact
    let part = ring.cam * ring.cell + rel;                   // the rest
    let c = whole.xz / i32(SHELTER_COL) + vec2<i32>(floor(part.xz / SHELTER_COL));
    let slot = (c.x & (SHELTER_N - 1)) + (c.y & (SHELTER_N - 1)) * SHELTER_N;
    if (f32(whole.y) + part.y < shelter[slot]) {
        return 0.0;
    }
    // (A tree keeps off up to four flakes in five.)
    let tree = shelter[SHELTER_N * SHELTER_N + slot] * 0.8;
    return 1.0 - smoothstep(own - 0.08, own + 0.08, tree - 0.08);
}

// (One round of mixing for a cell: this runs some thirty times a pixel.)
fn hash_cell3(c: vec3<i32>, seed: u32) -> u32 {
    return pcg((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u) ^ (seed * 2654435761u));
}

// One snowflake seen `d` (x, y: cm in the plane facing the camera) from its
// middle, `r` cm across the arms, a pixel being `px` cm there. Close by it
// is a six-armed star with side branches, turning slowly and seen at a
// tilt; small on screen, a soft dot. `h`: its own random number.
fn flake(d: vec2<f32>, r: f32, px: f32, h: u32, time: f32) -> f32 {
    let dist = length(d);
    let soft = max(r, 1.0 * px);
    let dot_a = (1.0 - smoothstep(0.45 * soft, soft, dist)) * clamp(r / soft, 0.45, 1.0);
    // (In a blizzard no flake shows its shape: they are gone past too fast.)
    let big = smoothstep(2.5, 5.0, r / px) * (1.0 - params.wx6.z);
    if (big <= 0.0 || dist > r) {
        return dot_a * (1.0 - big);
    }
    let turn = f32(h & 1023u) * 0.00614 + time * (f32((h >> 10u) & 255u) / 255.0 - 0.5) * 1.6;
    let tilt = 0.45 + 0.55 * abs(cos(time * (0.5 + f32((h >> 18u) & 63u) / 63.0) + f32(h >> 24u)));
    let q = vec2<f32>(d.x * cos(turn) - d.y * sin(turn), (d.x * sin(turn) + d.y * cos(turn)) / tilt) / r;
    let rad = length(q);
    if (rad > 1.0) {
        return 0.0;
    }
    // Folded into one arm: `along` it and `off` to its side.
    let sector = 1.0471976;
    let a = (fract(atan2(q.y, q.x) / sector + 0.5) - 0.5) * sector;
    let along = rad * cos(a);
    let off = rad * abs(sin(a));
    let edge = px / r;                       // a pixel, in the flake's own measure
    var line = off - 0.045;                  // the arm
    // Two pairs of side branches, at 60 degrees.
    for (var k = 0; k < 2; k++) {
        let at = 0.42 + 0.26 * f32(k);
        let len = 0.24 - 0.08 * f32(k);
        let p = vec2<f32>(along - at, off);
        let t = clamp(dot(p, vec2<f32>(0.5, 0.8660254)), 0.0, len);
        line = min(line, length(p - vec2<f32>(0.5, 0.8660254) * t) - 0.035);
    }
    line = min(line, rad - 0.17);            // the plate in the middle
    let star = (1.0 - smoothstep(-0.5 * edge, edge, line)) * (1.0 - smoothstep(0.9, 1.0, rad));
    return mix(dot_a, star, big);
}

// Where a point (cm, from the camera) is on screen, in pixels; z > 0 if in front.
fn on_screen(p: vec3<f32>) -> vec3<f32> {
    let z = dot(p, params.cam_fwd.xyz);
    let t = params.cam_fwd.w;
    let res = vec2<f32>(f32(params.width), f32(params.height));
    let ndc = vec2<f32>(dot(p, params.cam_right.xyz) / (res.x / res.y * t * z), dot(p, params.cam_up.xyz) / (t * z));
    return vec3<f32>((ndc.x * 0.5 + 0.5) * res.x, (0.5 - ndc.y * 0.5) * res.y, z);
}

// ------------------------------------------------- the falling particles ---
// Every drop and flake is a point in the world, drawn as a small square
// turned to the camera, on top of the finished picture.
//
// Nothing is stored for them. The air is divided into grids of cells fixed
// in the world: three sizes, 30 cm cells for what falls within arm's reach,
// 1 m cells out to 7 m, 3.7 m cells out to 26 m (beyond that it is the
// haze). Each cell holds up to two particles, at places of their own, and
// each grid falls and drifts as a whole at its own speed, so that not
// everything moves alike. One square is drawn for every particle of the
// 16 x 16 x 16 cells round the camera in each grid: its number says which
// cell it is, a hash of the cell says whether it is there and where.
//
// So rain passes by as you walk, falls the right way wherever you look
// (feet and zenith included), and is hidden by what stands in front.
//
// (Twice before this was done per pixel. First as streaks painted on
// cylinders round the camera: those turned and moved with the camera, rain
// stood still when you walked and seemed to rise when you looked about,
// and they left a hole at your feet. Then by walking each pixel's ray
// through the same grids as now: right, but 1 to 2.4 ms at 1280x720, most
// of it spent finding that a cell's flake was nowhere near the pixel.)
const FALL_SIDE: u32 = 16u;          // cells along one side of the block round the camera
const FALL_GRIDS: u32 = 3u;
// (gpu.rs draws 2 kinds x FALL_GRIDS x FALL_SIDE^3 cells x 2 to a cell: FALL_INSTANCES.)

struct FallOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) d: vec2<f32>,                          // from the particle's middle, cm, in the square's own axes
    @location(1) @interpolate(flat) shape: vec4<f32>,   // snow: radius, cm to a pixel, streak length, strength. Rain: half length on screen, width, -, strength
    @location(2) @interpolate(flat) more: vec4<f32>,    // snow: the way it is blown, in the square's axes (x, y); how far off; 1 for snow
    @location(3) @interpolate(flat) h: u32,
};

@vertex
fn vs_fall(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FallOut {
    var out: FallOut;
    out.clip = vec4<f32>(2.0, 2.0, 0.0, 1.0);   // nothing, until found otherwise
    let per_grid = FALL_SIDE * FALL_SIDE * FALL_SIDE * 2u;
    let snow = ii >= per_grid * FALL_GRIDS;
    let j = ii % (per_grid * FALL_GRIDS);
    let k = j / per_grid;
    let twin = j & 1u;
    let n = (j % per_grid) >> 1u;
    let idx = vec3<f32>(f32(n % FALL_SIDE), f32((n / FALL_SIDE) % FALL_SIDE), f32(n / (FALL_SIDE * FALL_SIDE))) - f32(FALL_SIDE / 2u);

    let amount = params.wx0.y;
    // Snow instead of rain at the camera's height, by the temperature there (both, near freezing).
    let snow_share = smoothstep(1.5, -0.5, temp_at(-params.sun_dir.w));
    let share = select(1.0 - snow_share, snow_share, snow);
    if (amount <= 0.0 || share <= 0.0) {
        return out;
    }
    let time = params.prev_right.w;
    let bl = params.wx6.z;                       // how much of a blizzard it is
    let fk = f32(k) * 1.5;
    let cell = array<f32, 3>(30.0, 105.0, 367.0)[k];
    let near = select(2.0 * cell, 9.0, k == 0u);
    let far = 7.0 * cell;
    let wind = vec3<f32>(params.wx5.x, 0.0, params.wx5.y);
    var vel: vec3<f32>;
    var chance: f32;
    if (snow) {
        // Snow sinks at half a metre a second or so, and wanders: each grid
        // its own way. In a blizzard it is driven by the wind, some 1.5 to
        // 2 m/s sideways while it sinks 3 m/s: about 30 degrees off the
        // plumb line. (Nearly level, and then at 45 degrees, it looked as if
        // little of it ever reached the ground.)
        vel = vec3<f32>(sin(fk * 2.4 + 0.5), 0.0, cos(fk * 1.9 + 1.0)) * (22.0 + 40.0 * bl) + wind * (160.0 + bl * (200.0 + 40.0 * fk))
            + vec3<f32>(0.0, -(48.0 + 9.0 * fk + 260.0 * bl), 0.0);
        chance = 0.18 + 0.52 * amount + 0.3 * bl;
    } else {
        vel = (wind + vec3<f32>(0.03 * sin(fk * 2.1), -1.0, 0.03 * cos(fk * 1.7))) * (820.0 + 70.0 * fk);
        chance = 0.18 + 0.52 * amount;
    }
    let seed = select(11u, 31u, snow) + k;

    // The camera in the grid's own space. (Kept small: whole cm wrapped at
    // 256 cells, where the grid repeats, before anything is a float.)
    let ring = params.rings[0];
    let period = i32(cell) * 256;
    let whole = ring.origin * (64 * i32(ring.cell));
    let wrapped = ((whole % vec3<i32>(period)) + vec3<i32>(period)) % vec3<i32>(period);
    let fseed = f32(seed);
    var moved = vel * time;
    // (A slow swirl of the whole grid. In a blizzard it is a gust: wider and quicker.)
    moved += vec3<f32>(sin(time * (0.41 + 0.5 * bl) + fseed), 0.3 * bl * sin(time * 0.9 + fseed), cos(time * (0.33 + 0.4 * bl) + 2.0 * fseed)) * select(4.0, 14.0 + 50.0 * bl, snow);
    moved -= floor(moved / f32(period)) * f32(period);
    let o = vec3<f32>(wrapped) + ring.cam * ring.cell - moved;

    let c = floor(o / cell) + idx;
    var h = hash_cell3(vec3<i32>(c) & vec3<i32>(255), seed);
    h = h * 747796405u + 2891336453u;
    if (twin == 1u) {
        h = h * 747796405u + 2891336453u;
    }
    if (f32(h >> 22u) / 1023.0 >= chance) {
        return out;
    }
    let h2 = (h ^ (h >> 15u)) * 2654435761u;
    let r3 = vec3<f32>(f32(h2 & 1023u), f32((h2 >> 10u) & 1023u), f32((h2 >> 20u) & 1023u)) / 1023.0;
    var rel = (c + 0.5 + (r3 - 0.5) * 0.5) * cell - o;
    if (snow) {
        // A flake swings from side to side as it sinks.
        let ph = f32(h2 >> 24u);
        rel += vec3<f32>(sin(time * (1.1 + r3.x) + ph), 0.25 * sin(time * (1.7 + r3.z) + ph * 2.0), cos(time * (0.9 + r3.y) + ph * 1.3)) * min(0.16 * cell, 7.0);
    }
    let dist = length(rel);
    if (dot(rel, params.cam_fwd.xyz) < 6.0 || dist > far) {
        return out;
    }
    // (The grid's first and last cells fade in and out: no shell where it ends.)
    let strength = smoothstep(near * 0.5, near, dist) * (1.0 - smoothstep(0.7 * far, far, dist))
        * unsheltered(rel, f32((h2 >> 3u) & 255u) / 255.0) * share;
    if (strength <= 0.0) {
        return out;
    }
    let rd = rel / dist;
    let px = dist * 2.0 * params.cam_fwd.w / f32(params.height);   // cm to a pixel, there
    let dir = normalize(vel);
    let across = dir - rd * dot(dir, rd);        // the way it moves, as seen from here
    let corner = vec2<f32>(f32(vi & 1u), f32(((vi + 1u) / 3u) & 1u)) * 2.0 - 1.0;   // two triangles: 00 10 01, 01 10 11... as a strip of six
    var ax: vec3<f32>;
    var ay: vec3<f32>;
    var half: vec2<f32>;
    if (snow) {
        ax = normalize(cross(rd, params.cam_up.xyz));
        ay = cross(ax, rd);
        let r = (0.4 + 0.6 * r3.x * r3.x) * max(1.0, cell / 60.0);
        // (Snow driven by the wind is a short streak, as rain is: what a flake covers in a hundredth of a second.)
        let blown = min(max(length(vel) - 150.0, 0.0) / 260.0, 0.12 * cell);
        half = vec2<f32>(max(r, px) + 0.5 * blown + px);
        out.shape = vec4<f32>(r, px, blown, strength * 0.9 * (1.0 - 0.3 * bl));
        out.more = vec4<f32>(dot(across, ax), dot(across, ay), dist, 1.0);
    } else {
        // A drop is a streak: as far as it falls while the eye holds one picture.
        let len = min(0.45 * cell, 12.0 + 0.1 * cell);
        let la = length(across);
        ay = select(cross(normalize(cross(rd, params.cam_up.xyz)), rd), across / max(la, 1e-5), la > 1e-3);
        ax = cross(rd, ay);
        let wide = max(0.07, 0.75 * px);
        half = vec2<f32>(wide + px, 0.5 * len * la + wide + px);
        out.shape = vec4<f32>(0.5 * len * la, wide, 0.0, strength * 0.5 * clamp(0.07 / wide, 0.3, 1.0));
        out.more = vec4<f32>(0.0, 0.0, dist, 0.0);
    }
    // Not one whose streak reaches back to the lens. A drop 6 to 9 cm ahead
    // has a streak 13 cm long, and seen nearly end-on (looking up into the
    // rain) one end of it is beside or behind the eye: projected, that
    // corner went off to anywhere, and for one frame the streak was a pale
    // sheet over a third of the picture. A white flash, a few times a
    // second. (Measured with a still camera in a shower, 900 frames: the
    // picture's mean brightness jumped by up to 38 of 255 from one frame to
    // the next before, 0.4 after.) So a drop is left out if any
    // corner is within 4 cm of the eye's plane, and fades in over the next
    // 8 cm so that none appears at a stroke. Clamping the corner instead
    // would bend the streak.
    let fwd = params.cam_fwd.xyz;
    let nearest = dot(rel, fwd) - abs(half.x * dot(ax, fwd)) - abs(half.y * dot(ay, fwd));
    if (nearest < 4.0) {
        return out;
    }
    out.shape.w *= smoothstep(4.0, 12.0, nearest);
    let d = corner * half;
    let at = on_screen(rel + ax * d.x + ay * d.y);
    out.clip = vec4<f32>(at.x / f32(params.width) * 2.0 - 1.0, 1.0 - at.y / f32(params.height) * 2.0, 0.5, 1.0);
    out.d = d;
    out.h = h2;
    return out;
}

@fragment
fn fs_fall(v: FallOut) -> @location(0) vec4<f32> {
    let x = min(u32(v.clip.x), params.width - 1u);
    let y = min(u32(v.clip.y), params.height - 1u);
    // Hidden by whatever stands nearer than it.
    let g = textureLoad(gpos, vec2<i32>(i32(x), i32(y)), 0);
    if (g.w >= 0.0 && v.more.z >= length(g.xyz)) {
        discard;
    }
    // Not over the readout, the clock and the sliders.
    if (overlay(x, y) >= 0.0 || menu_panel(x, y) >= 0.0 || ((params.gamma_correct & 6u) == 0u && clock(x, y) >= 0.0)) {
        discard;
    }
    var hit: f32;
    var tone: vec3<f32>;
    if (v.more.w > 0.5) {
        let a2 = v.more.xy;
        let blown = v.shape.z;
        let bb = v.d - a2 * clamp(dot(a2, v.d) / max(dot(a2, a2), 1e-6), -0.5 * blown, 0.5 * blown);
        hit = flake(bb, v.shape.x, v.shape.y, v.h, params.prev_right.w);
        tone = vec3<f32>(0.92, 0.94, 0.97);
    } else {
        let sy = clamp(v.d.y, -v.shape.x, v.shape.x);
        let dist = length(vec2<f32>(v.d.x, v.d.y - sy));
        let taper = 0.35 + 0.65 * (0.5 + 0.5 * sy / max(v.shape.x, 1e-3));      // brighter at its head
        hit = (1.0 - smoothstep(0.4 * v.shape.y, v.shape.y, dist)) * taper;
        tone = vec3<f32>(0.62, 0.66, 0.72);
    }
    // Lit by the sky, like everything else: pale by day, dim at night,
    // bright for the instant of a flash. Then what the display does to
    // every colour (contrast, and the screen's own curve).
    let day = smoothstep(-0.15, 0.3, params.misc.z);
    let glare = mix(0.06, 1.0, day) * mix(0.6, 1.0, params.wx3.w) + params.wx1.w * 1.5;
    var c = min(tone * glare, vec3<f32>(1.0));
    c = mix(c, c * c * (3.0 - 2.0 * c), CONTRAST);
    if ((params.gamma_correct & 1u) != 0u) {
        c = pow(c, vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(c, hit * v.shape.w);
}

// A point of the lightning's path: `f` = 0 at the cloud, 1 at the ground.
// It wanders more and more from the straight line on its way down.
fn bolt_at(f: f32, seed: f32, lean: f32) -> vec3<f32> {
    let top = params.wx2.z + params.sun_dir.w;     // the cloud base, from the camera's height
    let foot = vec3<f32>(params.wx4.x, params.sun_dir.w - 300.0, params.wx4.z);
    let i = floor(f * 12.0 + 0.5);
    let jag = vec2<f32>(hash21(vec2<f32>(i, seed)), hash21(vec2<f32>(i, seed + 9.0))) - 0.5;
    let wander = vec2<f32>(hash21(vec2<f32>(floor(i / 4.0), seed + 21.0)), hash21(vec2<f32>(floor(i / 4.0), seed + 33.0))) - 0.5;
    let side = (jag * 0.07 + wander * 0.16) * (top - foot.y) * sin(min(f, 1.0) * 3.14159) + vec2<f32>(lean) * (top - foot.y) * f;
    return vec3<f32>(foot.x + side.x, mix(top, foot.y, f), foot.z + side.y);
}

// The stroke: how bright it makes this pixel (a thin white core and a glow
// round it). Hidden by whatever stands in front of it.
fn bolt(fc: vec2<f32>, scene: f32) -> f32 {
    let seed = params.wx4.w;
    if (params.wx1.w <= 0.0 || seed < 0.0) {
        return 0.0;
    }
    var sum = 0.0;
    // The main channel in 12 pieces, then a side branch that leaves it a third of the way down.
    for (var k = 0; k < 17; k++) {
        var a: vec3<f32>;
        var b: vec3<f32>;
        var gain = 1.0;
        if (k < 12) {
            a = bolt_at(f32(k) / 12.0, seed, 0.0);
            b = bolt_at(f32(k + 1) / 12.0, seed, 0.0);
        } else {
            let leaves = 4.0 / 12.0;
            let f0 = leaves + f32(k - 12) / 12.0;
            let lean = 0.35 * (hash21(vec2<f32>(3.0, seed + 5.0)) - 0.5);
            a = bolt_at(f0, seed + f32(min(k - 12, 1)) * 57.0, 0.0) + vec3<f32>(lean, 0.0, -lean) * (f0 - leaves) * (params.wx2.z + 300.0);
            let f1 = f0 + 1.0 / 12.0;
            b = bolt_at(f1, seed + 57.0, 0.0) + vec3<f32>(lean, 0.0, -lean) * (f1 - leaves) * (params.wx2.z + 300.0);
            gain = 0.45 * (1.0 - f32(k - 12) / 5.0);
        }
        let sa = on_screen(a);
        let sb = on_screen(b);
        if (sa.z < 100.0 || sb.z < 100.0) {
            continue;
        }
        let far = 0.5 * (length(a) + length(b));
        if (scene > 0.0 && scene < far) {
            continue;
        }
        let ab = sb.xy - sa.xy;
        let h = clamp(dot(fc - sa.xy, ab) / max(dot(ab, ab), 1e-3), 0.0, 1.0);
        let d = length(fc - sa.xy - ab * h);
        // (The channel is some 30 cm across: a pixel at least, more when near.)
        let core = max(30.0 / (far * 2.0 * params.cam_fwd.w / f32(params.height)), 0.9);
        sum += gain * (exp(-d * d / (core * core)) + 0.10 / (1.0 + d * d / (core * core * 60.0)));
    }
    return sum * params.wx1.w;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

// FXAA: find the direction of a contrast edge and blur along it.
fn fxaa(fc: vec2<f32>) -> vec3<f32> {
    let i = vec2<i32>(fc);
    let m = px(i);
    let lnw = luma(px(i + vec2<i32>(-1, -1)));
    let lne = luma(px(i + vec2<i32>(1, -1)));
    let lsw = luma(px(i + vec2<i32>(-1, 1)));
    let lse = luma(px(i + vec2<i32>(1, 1)));
    let lm = luma(m);
    let lmin = min(lm, min(min(lnw, lne), min(lsw, lse)));
    let lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));
    if (lmax - lmin < max(0.03, lmax * 0.125)) {
        return m;
    }
    var dir = vec2<f32>(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));
    let reduce = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
    dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), vec2<f32>(-8.0), vec2<f32>(8.0));
    let a = 0.5 * (tex(fc + dir * (1.0 / 3.0 - 0.5)) + tex(fc + dir * (2.0 / 3.0 - 0.5)));
    let b = a * 0.5 + 0.25 * (tex(fc - dir * 0.5) + tex(fc + dir * 0.5));
    let lb = luma(b);
    if (lb < lmin || lb > lmax) {
        return a;
    }
    return b;
}

// With the eye in the lake (composite.wgsl: `dived`): how far aside, in pixels,
// the picture is looked up for the pixel at `fc`, and how much it is blurred
// there (pixels). What is seen through the surface from below is bent by its
// ripples and well out of focus (4 pixels of a picture 720 high); what is in the water wavers a little,
// and is the less sharp the further off it is.
fn dive_bend(fc: vec2<f32>) -> vec3<f32> {
    let wy = params.sun_dir.w;
    let rd = view_dir(fc);
    let g = textureLoad(gpos, vec2<i32>(fc.xy), 0);
    let dist = select(length(g.xyz), 1.0e9, g.w < 0.0);
    let t = params.prev_right.w;
    let h = f32(params.height);
    let ts = wy / max(rd.y, 1e-4);
    if (rd.y > 1e-4 && dist > ts) {
        let r = params.rings[0];
        let w = vec2<f32>(r.origin.xz * (64 * i32(r.cell))) + r.cam.xz * r.cell + rd.xz * ts;
        // Three trains of ripples of unlike size, each running its own way.
        var s = vec2<f32>(0.940, 0.342) * sin(dot(w, vec2<f32>(0.940, 0.342)) * 0.24 - t * 3.1)
              + vec2<f32>(0.139, 0.990) * sin(dot(w, vec2<f32>(0.139, 0.990)) * 0.20 - t * 2.6) * 0.8
              + vec2<f32>(0.545, 0.839) * sin(dot(w, vec2<f32>(0.545, 0.839)) * 0.076 - t * 1.7) * 1.3;
        // (Less with distance, as the ripples themselves: far along the surface they
        // are smaller than a pixel, and bent each pixel its own way, in steps.)
        s *= 1.0 / (1.0 + ts * ts / 250000.0);
        // (No more at a low angle than straight up: three times as much there tore the
        // trees on the shore into steps.)
        let lean = 1.0;
        let bend = vec2<f32>(dot(s, params.cam_right.xz), -dot(s, params.cam_fwd.xz + params.cam_up.xz)) * 0.0045 * h * lean;
        // (Not onto what is in the water: where the surface meets the bed or a boulder,
        // pieces of them were carried up into the trees behind, in steps.)
        let to = clamp(fc + bend, vec2<f32>(0.5), vec2<f32>(f32(params.width), h) - 0.5);
        let g2 = textureLoad(gpos, vec2<i32>(to), 0);
        let rd2 = view_dir(to);
        if (g2.w >= 0.0 && (rd2.y <= 1e-4 || length(g2.xyz) <= wy / rd2.y)) {
            return vec3<f32>(0.0, 0.0, 0.0055 * h * lean);
        }
        return vec3<f32>(bend, 0.0055 * h * lean);
    }
    // (Little of either: at 1.3 pixels of blur from 5 m on, the whole picture was out of focus.)
    let far = clamp(dist / 1500.0, 0.0, 1.0);
    return vec3<f32>(vec2<f32>(sin(fc.y / h * 19.0 + t * 1.3), sin(fc.x / h * 16.0 + t * 1.1)) * 0.0010 * h * far, 0.0007 * h * far);
}

@fragment
fn fs(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
    let x = min(u32(fc.x), params.width - 1u);
    let y = min(u32(fc.y), params.height - 1u);
    // FXAA is only for when temporal anti-aliasing is switched off. (A still
    // image is anti-aliased either way, by averaging jittered frames.)
    var c: vec3<f32>;
    if (params.sky4.w > 0.5 && params.sun_dir.w > 0.0 && params.mode == 0u) {
        let bend = dive_bend(fc.xy);
        let at = fc.xy + bend.xy;
        // (Twelve points over a disc: four at its rim showed four pictures, not a blurred one.)
        c = vec3<f32>(0.0);
        for (var k = 0; k < 12; k++) {
            let a = f32(k) * 2.399963;
            c += tex(at + vec2<f32>(cos(a), sin(a)) * sqrt((f32(k) + 0.5) / 12.0) * bend.z);
        }
        c /= 12.0;
    } else if (params.samples < 12u && (u32(params.misc.x) & F_TAA) == 0u) {
        c = fxaa(fc.xy);
    } else {
        let i = vec2<i32>(i32(x), i32(y));
        c = px(i);
        if (params.samples == 0u && (u32(params.misc.x) & F_SHARPEN) != 0u) {
            // Blending frames softens the picture a little; this puts the
            // crispness back: each pixel is pushed away from the average of
            // its four neighbours, but never beyond the darkest and brightest
            // of them, so edges get no halos.
            let a = px(i + vec2<i32>(0, -1));
            let b = px(i + vec2<i32>(-1, 0));
            let d = px(i + vec2<i32>(1, 0));
            let e = px(i + vec2<i32>(0, 1));
            let lo = min(c, min(min(a, b), min(d, e)));
            let hi = max(c, max(max(a, b), max(d, e)));
            // Less so where the neighbours already differ strongly (a dark
            // twig against the sky): such an edge is crisp as it is, and
            // sharpening it tripled every small wobble the anti-aliasing
            // leaves there, which showed as spots flaring up and fading in
            // thin foliage. Do not sharpen strong edges again without
            // measuring that (`--dump`, see docs/TECHNICAL.md).
            let edge = (luma(hi) - luma(lo)) / (luma(hi) + luma(lo) + 0.02);
            c = clamp(c + (c - (a + b + d + e) * 0.25) * SHARPEN * (1.0 - smoothstep(0.25, 0.7, edge)), lo, hi);
        }
    }
    // While the world loads (see `load_flags` in main.rs): the picture so
    // far, blurred and dimmed, behind the project's name and a progress bar.
    let loading = (params.gamma_correct & 4u) != 0u;
    let veil = f32((params.gamma_correct >> 16u) & 255u) / 255.0;
    if (loading) {
        var sum = vec3<f32>(0.0);
        let reach = 0.045 * f32(params.height) * veil;
        for (var k = 0; k < 32; k++) {
            let a = f32(k) * 2.399963;
            let r = sqrt((f32(k) + 0.5) / 32.0) * reach;
            sum += px(vec2<i32>(fc.xy + vec2<f32>(cos(a), sin(a)) * r));
        }
        c = mix(c, sum / 32.0 * 0.62 + vec3<f32>(0.015, 0.03, 0.045), veil);
    }
    // The lightning (see `bolt`). (Rain and snow are drawn over the picture afterwards: `vs_fall`.)
    if (!loading && params.wx1.w > 0.0 && params.mode == 0u) {
        let g = textureLoad(gpos, vec2<i32>(i32(x), i32(y)), 0);
        let scene = select(length(g.xyz), -1.0, g.w < 0.0);
        let stroke = bolt(fc.xy, scene);
        c += (vec3<f32>(1.0) - c) * min(vec3<f32>(0.85, 0.9, 1.0) * stroke, vec3<f32>(1.0));
    }
    let glow = bloom(fc.xy);
    c = c + glow / (vec3<f32>(1.0) + glow) * 0.75 * (vec3<f32>(1.0) - c);
    // Colour grade: a little more saturation, as in a painted background.
    // and firmer darks and lights (an S-shaped curve around the middle).
    c = mix(c, c * c * (3.0 - 2.0 * c), CONTRAST);
    c = max(mix(vec3<f32>(luma(c)), c, SATURATION), vec3<f32>(0.0));
    // Gentle darkening toward the corners.
    let uv = fc.xy / vec2<f32>(f32(params.width), f32(params.height)) - 0.5;
    c *= 1.0 - 0.45 * dot(uv, uv);
    if ((params.gamma_correct & 1u) != 0u) {
        c = pow(c, vec3<f32>(1.0 / 2.2));
    }
    // Tiny noise hides colour banding in the sky.
    let h = (x * 1973u + y * 9277u + params.frame * 26699u) | 1u;
    c += (f32((h * (h * h * 15731u + 789221u) + 1376312589u) & 1023u) / 1023.0 - 0.5) / 255.0;
    let dx = abs(i32(x) - i32(params.width / 2u));
    let dy = abs(i32(y) - i32(params.height / 2u));
    // Crosshair (not in saved images).
    if ((params.gamma_correct & 70u) == 0u && ((dx < 1 && dy > 2 && dy < 9) || (dy < 1 && dx > 2 && dx < 9))) {
        c = vec3<f32>(1.0) - c;
    }
    let ov = overlay(x, y);
    if (ov >= 0.0) {
        c = mix(c * 0.3, vec3<f32>(1.0, 0.95, 0.8), ov);
    }
    let mn = menu_panel(x, y);
    if (mn >= 0.0) {
        c = mix(c * 0.12 + vec3<f32>(0.035, 0.04, 0.05), vec3<f32>(1.0, 0.95, 0.8), mn);
    }
    if ((params.gamma_correct & 6u) == 0u) {
        let ck = clock(x, y);
        if (ck >= 0.0) {
            c = mix(c * 0.3, vec3<f32>(1.0, 0.95, 0.8), ck);
        }
    }
    if (loading) {
        c = mix(c, vec3<f32>(1.0, 0.97, 0.88), title(i32(x), i32(y)) * veil);
    }
    return vec4<f32>(c, 1.0);
}

// The loading screen's lettering: 1 on the project's name and on the
// progress bar, less on the bar's empty part, 0 elsewhere.
fn title(x: i32, y: i32) -> f32 {
    // KARST, as glyphs of the 3x5 font (with a K that cannot be read as an H).
    let name = array<u32, 5>(23861u, FONT[10], FONT[27], FONT[28], FONT[29]);
    let w = i32(params.width);
    let h = i32(params.height);
    let sc = max(h / 60, 2);
    let left = w / 2 - (19 * sc) / 2;
    let top = (h * 2) / 5;
    let gx = x - left;
    let gy = y - top;
    if (gx >= 0 && gx < 19 * sc && gy >= 0 && gy < 5 * sc) {
        let col = gx / sc;
        let row = gy / sc;
        if (col % 4 < 3 && ((name[col / 4] >> u32(14 - (row * 3 + col % 4))) & 1u) == 1u) {
            return 1.0;
        }
        return 0.0;
    }
    // The bar, under the name.
    let half = (h * 3) / 10;
    let by = top + 8 * sc;
    let thick = max(sc / 3, 2);
    if ((params.gamma_correct & 8u) != 0u) {
        // Ready: the invitation to come in, pulsing slowly.
        let es = max(sc / 3, 2);
        let ex = x - (w / 2 - (20 * 4 * es) / 2);
        let ey = y - (by - 2 * es);
        if (ex >= 0 && ey >= 0 && ex < 20 * 4 * es && ey < 5 * es) {
            let k = u32(ex / (4 * es));
            let code = (ENTER[k / 5u] >> (6u * (k % 5u))) & 63u;
            let gx2 = u32((ex % (4 * es)) / es);
            let gy2 = u32(ey / es);
            if (gx2 < 3u && code < 41u && ((FONT[code] >> (14u - (gy2 * 3u + gx2))) & 1u) == 1u) {
                return 0.75 + 0.25 * sin(f32(params.frame) * 0.07);
            }
        }
    } else if (y >= by && y < by + thick && abs(x - w / 2) <= half) {
        let done = f32((params.gamma_correct >> 8u) & 255u) / 255.0;
        return select(0.22, 1.0, f32(x - (w / 2 - half)) <= done * f32(2 * half));
    }
    // And the keys, under the bar.
    return 0.8 * help(x, y, by + 4 * sc);
}
// The keys, listed on the loading screen: 14 lines of 32 characters,
// five to a word (six bits each, codes of `FONT`). The text is kept with
// the controls at the top of main.rs; regenerate this table when they change.
const HELP_LINES: i32 = 15;
const HELP_COLS: i32 = 32;
const HELP: array<u32, 96> = array<u32, 96>(641057440u, 647653798u, 176318886u, 647652629u, 647653798u, 647653798u, 306563494u, 647653199u, 647653798u, 647591835u, 647653798u, 647653798u, 479881638u, 641254041u, 647653798u, 377043366u, 647653785u, 647653798u, 647653798u, 647652326u, 647653798u, 261777830u, 647915669u, 642863776u, 647653798u, 175532454u, 245004683u, 647652124u, 477726118u, 409033102u, 643664276u, 255691175u, 242345494u, 490530150u, 305555878u, 647653776u, 647653798u, 647653798u, 509700518u, 309224348u, 647615568u, 223684491u, 647653798u, 647653798u, 546990502u, 643097489u, 647653798u, 510441894u, 309486684u, 647652259u, 647653798u, 647652646u, 647653798u, 228223398u, 388655242u, 273250701u, 573728593u, 642049356u, 647575975u, 647653798u, 460948582u, 544048102u, 664327882u, 338731750u, 647653789u, 647653798u, 174483878u, 496559902u, 647554450u, 647653798u, 647563686u, 647653798u, 647653798u, 641037472u, 647914968u, 647558104u, 261777830u, 647653761u, 647653798u, 171555238u, 645260813u, 647653798u, 647653798u, 647525350u, 647653798u, 362441126u, 309662738u, 238445591u, 643113629u, 87976358u, 155085286u, 647653798u, 243050278u, 408316390u, 221930314u, 647612242u);
// "PRESS SPACE TO ENTER", the same way: shown in place of the bar once the world is ready.
const ENTER: array<u32, 4> = array<u32, 4>(477161177u, 204052262u, 643946894u, 456775118u);

// 1 on the lettering of the key list, which starts `top` pixels down.
fn help(x: i32, y: i32, top: i32) -> f32 {
    let sc = max(i32(params.height) / 300, 2);
    let gx = x - (i32(params.width) / 2 - (HELP_COLS * 4 * sc) / 2);
    let gy = y - top;
    if (gx < 0 || gy < 0 || gx >= HELP_COLS * 4 * sc || gy >= HELP_LINES * 8 * sc) {
        return 0.0;
    }
    let k = u32((gy / (8 * sc)) * HELP_COLS + gx / (4 * sc));
    let code = (HELP[k / 5u] >> (6u * (k % 5u))) & 63u;
    let px = u32((gx % (4 * sc)) / sc);
    let py = u32((gy % (8 * sc)) / sc);
    if (px < 3u && py < 5u && code < 41u && ((FONT[code] >> (14u - (py * 3u + px))) & 1u) == 1u) {
        return 1.0;
    }
    return 0.0;
}

