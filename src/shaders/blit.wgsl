// Shows the final image: tonemap, anti-alias edges, vignette, crosshair.

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;

// 3x5 pixel font: digits, A-Z, ". : space / -". 15 bits per glyph, top row first.
const FONT: array<u32, 41> = array<u32, 41>(31599u, 11415u, 29671u, 29647u, 23497u, 31183u, 31215u, 29257u, 31727u, 31695u, 11245u, 27566u, 14627u, 27502u, 31143u, 31140u, 14699u, 23533u, 29847u, 4714u, 23469u, 18727u, 24557u, 27501u, 11114u, 27556u, 11123u, 27565u, 14478u, 29842u, 23407u, 23402u, 23549u, 23213u, 23186u, 29351u, 2u, 1040u, 0u, 4772u, 448u);

// The readout in the top-left corner: 10 lines of 20 characters, stored after
// the image in the work buffer. Returns 1 on a glyph pixel, 0 on the panel
// behind it, -1 outside.
fn overlay(x: u32, y: u32) -> f32 {
    let at = 3u * params.width * params.height;
    let first = accum[at];
    if (first.x < 0.0) {
        return -1.0;
    }
    let sc = max(params.height / 360u, 1u);
    let m = 6u * sc;
    if (x < m || y < m) {
        return -1.0;
    }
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

// The clock and calendar in the top-right corner, and (while the mouse is
// free) the two sliders at the bottom: time of day, by minutes, and date,
// by days. Returns 1 on lettering and knobs, 0.5 on a slider's track, 0 on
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
    // Clock and calendar: two lines, the date under the time.
    let s2 = 2 * sc;
    let left = w - 6 * sc - 24 * s2;
    let top = 6 * sc;
    if (x >= left - 2 * sc && x < w - 4 * sc && y >= top - 2 * sc && y < top + 13 * s2) {
        var time = array<u32, 6>(38u, minutes / 600u, (minutes / 60u) % 10u, 37u, (minutes % 60u) / 10u, minutes % 10u);
        if (hour < 0.0) {
            time = array<u32, 6>(38u, 38u, 38u, 38u, 38u, 38u);
        }
        let date = array<u32, 6>(day / 10u, day % 10u, 38u, MONTHS[mi * 3u], MONTHS[mi * 3u + 1u], MONTHS[mi * 3u + 2u]);
        return select(0.0, 1.0, word(time, x - left, y - top, s2) || word(date, x - left, y - top - 7 * s2, s2));
    }
    if ((params.gamma_correct & 32u) == 0u) {
        return -1.0;
    }
    let x0 = w / 5;
    let x1 = (w * 4) / 5;
    if (x < x0 - 26 * sc || x >= x1 + 8 * sc || y < h - 36 * sc || y >= h - 6 * sc) {
        return -1.0;
    }
    for (var k = 0; k < 2; k++) {
        let ty = h - (14 + 14 * k) * sc;
        var name = array<u32, 6>(29u, 18u, 22u, 14u, 38u, 38u);   // TIME
        if (k == 1) {
            name = array<u32, 6>(13u, 10u, 29u, 14u, 38u, 38u);   // DATE
        }
        if (word(name, x - (x0 - 22 * sc), y - (ty - 2 * sc), sc)) {
            return 1.0;
        }
        let along = select(f32(minutes) / 1440.0, month / 12.0, k == 1);
        let knob = x0 + i32(along * f32(x1 - x0));
        if (abs(x - knob) <= sc && abs(y - ty) <= 4 * sc && (k == 1 || hour >= 0.0)) {
            return 1.0;
        }
        if (x >= x0 && x <= x1) {
            // The track, with a tick every three hours or every month.
            let parts = select(8, 12, k == 1);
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

@fragment
fn fs(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
    let x = min(u32(fc.x), params.width - 1u);
    let y = min(u32(fc.y), params.height - 1u);
    // FXAA is only for when temporal anti-aliasing is switched off. (A still
    // image is anti-aliased either way, by averaging jittered frames.)
    var c: vec3<f32>;
    if (params.samples < 12u && (u32(params.misc.x) & F_TAA) == 0u) {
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
            // measuring that (`--dump`, see the README).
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
    if ((params.gamma_correct & 6u) == 0u && ((dx < 1 && dy > 2 && dy < 9) || (dy < 1 && dx > 2 && dx < 9))) {
        c = vec3<f32>(1.0) - c;
    }
    let ov = overlay(x, y);
    if (ov >= 0.0) {
        c = mix(c * 0.3, vec3<f32>(1.0, 0.95, 0.8), ov);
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

