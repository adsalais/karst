//! The weather: what the sky is doing, how warm it is, and what that has
//! left on the ground.
//!
//! One number says what the sky is doing, from 0 (not a cloud) to 1 (a
//! thunderstorm). Everything the shaders draw follows from it through the
//! tables below: how much of the sky the clouds cover, their kind, how low
//! they hang, rain, haze, wind. The number moves slowly, so the sky changes
//! the way a real one does: fair-weather cumulus thicken and join into a
//! deck, the deck lowers and darkens, rain sets in, and for a storm towers
//! grow out of it. Left alone it wanders by itself, by the season; the
//! weather slider (or `--weather`) holds it where you put it.
//!
//! The temperature is that of the lake shore: the season's, warmer in the
//! afternoon than before dawn (less so under cloud), cooler in rain. It
//! falls with height, 6 degrees per 100 m (ten times the real rate: the
//! mountains here are a tenth as high, and should still be cold on top).
//! Below freezing the rain is snow, which builds up, by height; above, it
//! melts again. The lake freezes over in a cold spell, from its shores in.
//!
//! Nothing here jumps: every quantity eases toward where it is going, so
//! the picture never changes from one frame to the next except in a flash
//! of lightning. (See "Weather" in docs/TECHNICAL.md for how each is drawn.)

use glam::{DVec2, DVec3, Vec3};

/// Degrees lost per cm of height.
pub const LAPSE: f32 = 0.0006;
/// The snow on the ground is kept for this many heights above the lake, this far apart (cm).
pub const BANDS: usize = 16;
pub const BAND_CM: f32 = 3000.0;
const MAX_SNOW_CM: f32 = 100.0;
/// One day of weather takes this many seconds, whether the clock runs or not.
const DAY_S: f64 = 480.0;

/// What a value of the weather number means, as the readout and the clock show it.
/// The words `name` can give, in the order the display shader has them (WEATHER_WORDS in blit.wgsl).
pub const NAMES: [&str; 11] = ["CLEAR", "FAIR", "CLOUDY", "GREY", "SHOWER", "RAIN", "STORM", "SNOW", "FLURRY", "FOG", "BLIZZARD"];

pub fn name(w: f32, precip: f32, snowing: bool, fog: f32) -> &'static str {
    if precip > 0.02 {
        return match (snowing, w > 0.93, precip > 0.55) {
            (true, true, _) => "BLIZZARD",
            (true, _, true) => "SNOW",
            (true, _, false) => "FLURRY",
            (false, true, _) => "STORM",
            (false, false, true) => "RAIN",
            (false, false, false) => "SHOWER",
        };
    }
    if fog > 0.45 {
        return "FOG";
    }
    match w {
        w if w < 0.07 => "CLEAR",
        w if w < 0.28 => "FAIR",
        w if w < 0.55 => "CLOUDY",
        _ => "GREY",
    }
}

/// A value read off a table of (weather number, value) pairs, straight lines between them.
fn table(w: f32, pts: &[(f32, f32)]) -> f32 {
    let mut prev = pts[0];
    for &p in pts {
        if w <= p.0 {
            let t = if p.0 > prev.0 { (w - prev.0) / (p.0 - prev.0) } else { 0.0 };
            return prev.1 + (p.1 - prev.1) * t;
        }
        prev = p;
    }
    prev.1
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth noise of one number, 0 to 1.
fn noise1(x: f64, seed: u32) -> f32 {
    let i = x.floor();
    let f = (x - i) as f32;
    let h = |k: f64| {
        let mut v = (k as i64 as u32).wrapping_mul(747796405).wrapping_add(seed.wrapping_mul(2891336453));
        v = ((v >> ((v >> 28) + 4)) ^ v).wrapping_mul(277803737);
        ((v >> 22) ^ v) as f32 / u32::MAX as f32
    };
    let u = f * f * (3.0 - 2.0 * f);
    h(i) + (h(i + 1.0) - h(i)) * u
}

/// A stroke of lightning.
#[derive(Clone, Copy)]
struct Bolt {
    /// Where it meets the ground, world cm.
    pos: DVec3,
    age: f32,
    seed: u32,
    /// When its return strokes come (s after the first), and how bright.
    strokes: [(f32, f32); 3],
}

pub struct Weather {
    /// 0 clear ... 1 thunderstorm: what the sky is doing now.
    pub now: f32,
    /// Where it has been put by hand (None: it wanders by itself).
    pub manual: Option<f32>,
    /// Degrees added to the temperature by hand.
    pub temp_offset: f32,
    /// The weather's own clock, in days.
    clock: f64,
    /// Temperature at the lake's level now, degrees C.
    pub temp: f32,
    /// Snow lying at each height, cm (see `BANDS`).
    pub snow: [f32; BANDS],
    /// How far the lake has frozen over, 0 to 1.
    pub ice: f32,
    /// How wet the ground is, 0 to 1.
    pub wet: f32,
    /// How far the clouds have drifted, cm.
    drift: DVec2,
    bolt: Option<Bolt>,
    /// Seconds to the next stroke of lightning.
    next_bolt: f32,
    /// Brightness of the flash, held a few frames longer than the flash itself (see `taa` in composite.wgsl).
    flash_tail: f32,
    rng: u32,
    month: f32,
    /// Mist and fog now (eased), and how strongly the sun draws rays in the haze.
    mist: f32,
    fog: f32,
    rays: f32,
    /// The share of sunlight the clouds let through on average, last frame: to tell when the light is changing.
    sun_mean_prev: f32,
    /// The light changed noticeably this frame (the lighting's memory should be kept short).
    pub light_moving: bool,
    /// Mist, fog and sun rays held at given strengths (for pictures: `--mist`, `--fog`, `--rays`).
    pub held: [Option<f32>; 3],
}

impl Weather {
    /// The weather as it would be at this time of year and day, with the
    /// snow and ice that such a season leaves. `manual`, `temp`: held by hand.
    pub fn new(month: f32, hour: Option<f32>, manual: Option<f32>, temp: Option<f32>) -> Weather {
        let mut w = Weather {
            now: 0.0,
            manual,
            temp_offset: 0.0,
            clock: 40.0 + month as f64 * 30.0,
            temp: 0.0,
            snow: [0.0; BANDS],
            ice: 0.0,
            wet: 0.0,
            drift: DVec2::ZERO,
            bolt: None,
            next_bolt: 4.0,
            flash_tail: 0.0,
            rng: 0x9E3779B9,
            month,
            mist: 0.0,
            fog: 0.0,
            rays: 0.0,
            sun_mean_prev: 1.0,
            light_moving: false,
            held: [None; 3],
        };
        w.now = manual.unwrap_or_else(|| w.wanted(month, hour));
        w.temp = w.natural_temp(month, hour);
        if let Some(t) = temp {
            w.temp_offset = t - w.temp;
            w.temp = t;
        }
        // What the season has left: snow where the month's mean is below
        // freezing (or where it is freezing now, if the cold was asked for), ice likewise.
        let cold = Self::mean_temp(month).min(w.temp);
        for (i, s) in w.snow.iter_mut().enumerate() {
            *s = Self::settled_snow(cold - LAPSE * BAND_CM * i as f32);
        }
        w.ice = Self::settled_ice(cold);
        w.wet = if w.precip() > 0.0 { 1.0 } else { 0.0 };
        let (m, f) = w.haze_wanted(hour);
        (w.mist, w.fog) = (m, f);
        w.sun_mean_prev = w.sun_mean();
        w
    }

    /// The mean temperature of a month at the lake: -2 in January, 20 in July.
    fn mean_temp(month: f32) -> f32 {
        9.0 + 11.0 * ((month - 6.3) / 12.0 * std::f32::consts::TAU).cos()
    }

    /// The snow a season with this mean temperature leaves lying, cm.
    fn settled_snow(mean: f32) -> f32 {
        ((-mean - 0.5) * 4.0).clamp(0.0, 70.0)
    }

    /// The temperature at the lake without what was added by hand.
    fn natural_temp(&self, month: f32, hour: Option<f32>) -> f32 {
        let cover = self.cover();
        // Clear days are warm and clear nights cold; under cloud the day is even.
        let swing = hour.map_or(0.0, |h| (5.5 - 4.0 * cover) * ((h - 15.0) / 24.0 * std::f32::consts::TAU).cos());
        // A spell of a few days, warmer or colder than the season.
        let spell = (noise1(self.clock / 3.1, 77) - 0.5) * 6.0;
        Self::mean_temp(month) + swing + spell - 2.5 * self.precip() - 2.0 * self.storm()
    }

    /// Where the weather is heading when left to itself.
    fn wanted(&self, month: f32, hour: Option<f32>) -> f32 {
        // 1 in late July, -1 in late January.
        let summer = ((month - 6.8) / 12.0 * std::f32::consts::TAU).cos();
        // Fronts come through every day or two. Summers are sunnier and
        // winters greyer, but every month has its clear days and its wet ones.
        let n = 0.65 * noise1(self.clock * 0.9, 1) + 0.35 * noise1(self.clock * 2.7, 2);
        // (Up to 0.88, heavy rain or snow. Thunder and blizzards come only as below.)
        let w = (0.41 - 0.16 * summer + (n - 0.5) * 1.5).clamp(0.0, 0.88);
        // Thunderstorms are rare and belong to summer: on one day in
        // fifteen or so at its height the afternoon builds one, which is
        // over by night. None in the cold half of the year.
        let brewing = hour.map_or(0.0, |h| smoothstep(13.0, 17.0, h) * (1.0 - smoothstep(19.0, 22.0, h)));
        let today = smoothstep(0.78, 0.86, noise1(self.clock.floor() + 0.5, 3));
        let thunder = smoothstep(0.2, 0.7, summer) * brewing * today;
        // Winter has its own: the worst of the sky, which in the cold is a
        // blizzard (see `blizzard_at`). Once begun it lasts, from half a
        // day up to three days, night included. One stretch of four days
        // in seven or so has one, starting at any time within it.
        let stretch = (self.clock / 4.0).floor();
        let length = 0.5 + 2.5 * noise1(stretch, 12) as f64;
        let begins = stretch * 4.0 + noise1(stretch, 13) as f64 * (4.0 - length);
        let into = (self.clock - begins) as f32;
        // (It comes on and dies down over an hour and a half.)
        let raging = if noise1(stretch, 11) < 0.15 { smoothstep(0.0, 0.06, into) * (1.0 - smoothstep(length as f32 - 0.06, length as f32, into)) } else { 0.0 };
        let storm = thunder.max(smoothstep(0.2, 0.7, -summer) * raging);
        w + (1.0 - w) * storm
    }

    /// (mist over the low ground, fog everywhere) that the hour and the weather call for.
    fn haze_wanted(&self, hour: Option<f32>) -> (f32, f32) {
        // Mist gathers over the water in the small hours of a clear, calm
        // night and burns off in the morning; more of it in the cold half of
        // the year, and after rain. Some days have none, some have fog.
        let dawn = hour.map_or(0.0, |h| smoothstep(1.0, 5.5, h) * (1.0 - smoothstep(7.5, 10.0, h)));
        let calm = 1.0 - smoothstep(0.3, 0.6, self.now);
        let cool = smoothstep(16.0, 6.0, self.temp);
        let today = noise1((self.clock + 0.25).floor(), 5);
        let mist = dawn * calm * (0.25 + 0.75 * cool) * smoothstep(0.2, 0.7, today + 0.4 * self.wet);
        let fog = dawn * calm * cool * smoothstep(0.72, 0.95, today) * 0.9;
        (mist.max(0.25 * self.wet * cool * calm), fog)
    }

    // What the weather number means for the sky. (The shaders get these; see `uniforms`.)

    /// The share of the sky the low clouds cover.
    pub fn cover(&self) -> f32 {
        table(self.now, &[(0.0, 0.0), (0.15, 0.24), (0.35, 0.46), (0.5, 0.68), (0.65, 0.93), (0.8, 1.0), (1.0, 1.0)])
    }
    /// Their kind: 0 a flat layer, 0.5 heaps, 1 storm towers.
    fn kind(&self) -> f32 {
        table(self.now, &[(0.0, 0.5), (0.35, 0.55), (0.5, 0.36), (0.65, 0.12), (0.82, 0.18), (1.0, 1.0)])
    }
    /// How high their base is above the lake, and how thick the layer is, cm.
    fn base_and_depth(&self) -> (f32, f32) {
        (
            table(self.now, &[(0.0, 78000.0), (0.35, 66000.0), (0.5, 52000.0), (0.65, 36000.0), (0.8, 24000.0), (1.0, 27000.0)]),
            table(self.now, &[(0.0, 40000.0), (0.35, 70000.0), (0.5, 55000.0), (0.65, 45000.0), (0.8, 110000.0), (1.0, 420000.0)]),
        )
    }
    /// Rain or snow, 0 to 1.
    pub fn precip(&self) -> f32 {
        table(self.now, &[(0.0, 0.0), (0.6, 0.0), (0.7, 0.3), (0.8, 0.6), (0.9, 0.85), (1.0, 1.0)])
    }
    /// How much of a blizzard it is where it is `t` degrees: the worst of
    /// the weather, in the frost. Driving snow, wind, and little to be seen.
    pub fn blizzard_at(&self, t: f32) -> f32 {
        smoothstep(0.88, 0.97, self.now) * smoothstep(0.5, -2.0, t)
    }
    fn storm(&self) -> f32 {
        smoothstep(0.86, 1.0, self.now)
    }
    /// The share of sunlight that gets through the clouds, on average.
    fn sun_mean(&self) -> f32 {
        1.0 - 0.96 * smoothstep(0.3, 0.95, self.cover())
    }
    /// Is it snow that falls at this height above the lake (cm)?
    pub fn snowing_at(&self, above_lake: f32) -> bool {
        self.temp - LAPSE * above_lake < 0.5
    }
    pub fn fog(&self) -> f32 {
        self.fog.max(self.mist * 0.5)
    }

    fn rand(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(747796405).wrapping_add(2891336453);
        let v = ((self.rng >> ((self.rng >> 28) + 4)) ^ self.rng).wrapping_mul(277803737);
        ((v >> 22) ^ v) as f32 / u32::MAX as f32
    }

    /// Set the temperature at the lake by hand: from now on the natural one, shifted by the difference.
    /// The lake's ice follows at once, in any season, as it follows the
    /// calendar when that is turned by hand: left to itself it takes a
    /// minute at -8 degrees to close and more than three at -3, and one who
    /// had just pulled the cold down in July saw open water and no ice.
    pub fn set_temp(&mut self, t: f32) {
        self.temp_offset += t - self.temp;
        self.temp = t;
        self.ice = Self::settled_ice(t);
    }

    /// How far the lake is frozen once it has been this cold for long.
    fn settled_ice(cold: f32) -> f32 {
        ((-cold - 0.5) * 0.25).clamp(0.0, 1.0)
    }

    /// Strike now (for pictures of lightning: `--flash`).
    pub fn strike(&mut self, cam: DVec3, yaw: f32) {
        let seed = (self.rand() * 65535.0) as u32;
        let dist = 60000.0 + 90000.0 * self.rand() as f64;
        let az = yaw as f64 + (self.rand() as f64 - 0.5) * 0.7;
        self.bolt = Some(Bolt { pos: cam + DVec3::new(az.sin() * dist, 0.0, az.cos() * dist), age: 0.02, seed, strokes: [(0.0, 1.0), (9.0, 0.0), (9.0, 0.0)] });
    }

    /// Move the weather on by `dt` seconds. `hour`: of the day, if the sun
    /// follows the clock; `sun_h`: the sine of the sun's height.
    pub fn update(&mut self, dt: f32, month: f32, hour: Option<f32>, sun_h: f32, cam: DVec3, yaw: f32) {
        let dt = dt.clamp(0.0, 0.25);
        self.clock += dt as f64 / DAY_S;
        // The sky eases toward where it is going: in half a minute by
        // itself, in a few seconds when put somewhere by hand.
        let (goal, tau) = match self.manual {
            Some(m) => (m, 4.0),
            None => (self.wanted(month, hour), 30.0),
        };
        self.now += (goal - self.now) * (1.0 - (-dt / tau).exp());
        let natural = self.natural_temp(month, hour) + self.temp_offset;
        self.temp += (natural - self.temp) * (1.0 - (-dt / 3.0).exp());
        let (mist, fog) = self.haze_wanted(hour);
        self.mist += (mist - self.mist) * (1.0 - (-dt / 8.0).exp());
        self.fog += (fog - self.fog) * (1.0 - (-dt / 8.0).exp());

        // The clouds go with the wind, faster in bad weather.
        let wind = 250.0 + 500.0 * self.now as f64 + 900.0 * self.storm() as f64; // cm/s
        self.drift += DVec2::new(0.94, 0.34) * wind * dt as f64;

        // Snow, by height: it builds up where it is freezing and something
        // falls, and melts where it is not (faster in rain).
        let precip = self.precip();
        let jump = (month - self.month + 6.0).rem_euclid(12.0) - 6.0;
        self.month = month;
        let worst = smoothstep(0.88, 0.97, self.now);
        for (i, s) in self.snow.iter_mut().enumerate() {
            let t = self.temp - LAPSE * BAND_CM * i as f32;
            let as_snow = smoothstep(1.5, -0.5, t);
            // (Heavy snow lays 6 cm in a minute, a day of it half a metre; a
            // blizzard two and a half times that. It lies up to a metre deep.)
            *s += precip * as_snow * 0.12 * (1.0 + 1.5 * worst * smoothstep(0.5, -2.0, t)) * dt;   // (a blizzard piles it up: `blizzard_at`)
            // It melts only above freezing: by the warmth, and faster in rain.
            // (Between 0 and -0.5 some of what falls is rain already; it
            // does not melt what lies there.)
            if t > 0.0 {
                *s -= (t * 0.035 + precip * (1.0 - as_snow) * 0.2) * dt;
            }
            // When the calendar is turned by hand the snow follows the
            // season at once: there is no time for it to fall or melt.
            let settled = Self::settled_snow(Self::mean_temp(month) + self.temp_offset - LAPSE * BAND_CM * i as f32);
            *s += (settled - *s) * (jump.abs() * 2.5).min(1.0);
            *s = s.clamp(0.0, MAX_SNOW_CM);
        }
        // The lake: a minute of hard frost closes it, a mild day opens it again.
        if self.temp < -0.5 {
            self.ice += (-self.temp - 0.5) * 0.0020 * dt;
        } else if self.temp > 0.5 {
            self.ice -= (self.temp - 0.5) * 0.0045 * dt;
        }
        self.ice += (Self::settled_ice(Self::mean_temp(month) + self.temp_offset) - self.ice) * (jump.abs() * 2.5).min(1.0);
        self.ice = self.ice.clamp(0.0, 1.0);
        // The ground gets wet in rain and dries in half a minute or so, sooner in the sun.
        let rain = precip * smoothstep(-0.5, 1.5, self.temp);
        self.wet += rain * 0.22 * dt;
        self.wet -= (0.012 + 0.03 * sun_h.max(0.0) * self.sun_mean()) * dt * if rain > 0.0 { 0.0 } else { 1.0 };
        self.wet = self.wet.clamp(0.0, 1.0);

        // Rays of sun in the haze: a low sun, broken cloud, damp air. Rare.
        let broken = smoothstep(0.25, 0.42, self.cover()) * (1.0 - smoothstep(0.72, 0.9, self.cover()));
        let low = smoothstep(0.02, 0.12, sun_h) * (1.0 - smoothstep(0.45, 0.7, sun_h));
        let damp = smoothstep(0.2, 0.6, self.mist.max(self.wet * 0.8).max(noise1(self.clock * 5.0, 9) * 0.75));
        let rays = broken * low * damp;
        self.rays += (rays - self.rays) * (1.0 - (-dt / 6.0).exp());

        // Lightning.
        let storm = self.storm() * smoothstep(1.0, 4.0, self.temp);
        if let Some(b) = &mut self.bolt {
            b.age += dt;
            if b.age > 0.6 {
                self.bolt = None;
            }
        }
        if storm > 0.0 {
            self.next_bolt -= dt;
            if self.next_bolt <= 0.0 && self.bolt.is_none() {
                // Some are near and most are far; a little more often ahead of you, to be seen.
                let dist = 30000.0 + 500000.0 * (self.rand() as f64).powi(2);
                let az = if self.rand() < 0.5 { yaw as f64 + (self.rand() as f64 - 0.5) * 1.6 } else { self.rand() as f64 * std::f64::consts::TAU };
                let seed = (self.rand() * 65535.0) as u32;
                let strokes = [(0.0, 1.0), (0.07 + 0.08 * self.rand(), if self.rand() < 0.7 { 0.8 } else { 0.0 }), (0.22 + 0.1 * self.rand(), if self.rand() < 0.4 { 0.6 } else { 0.0 })];
                self.bolt = Some(Bolt { pos: cam + DVec3::new(az.sin() * dist, 0.0, az.cos() * dist), age: 0.0, seed, strokes });
                self.next_bolt = (2.0 + 22.0 * (1.0 - storm)) * (0.3 + 1.4 * self.rand());
            }
        } else {
            self.next_bolt = self.next_bolt.max(2.0);
        }
        self.flash_tail = (self.flash_tail - dt * 4.0).max(self.flash());

        self.hold();
        let sun_mean = self.sun_mean();
        self.light_moving = (sun_mean - self.sun_mean_prev).abs() > 0.0004 || self.flash_tail > 0.0;
        self.sun_mean_prev = sun_mean;
    }

    /// For the README's animations (`--film` in lib.rs): the weather put
    /// where a script wants it, instead of left to evolve. `t` runs from 0
    /// to 1 through the film; returns the month and the hour to show.
    ///
    /// - `seasons`: a year from midsummer to midsummer under a sky kept
    ///   clear throughout, at two in the afternoon. The winter comes in
    ///   cold and dry (frost, the lake freezing), then the snow builds up
    ///   through January, lies in February and melts in March, sooner by
    ///   the lake than on the heights. (Snow out of a blue sky: the film
    ///   shows the ground's year, not the weather's.)
    /// - `weather`: a January noon, mild and clear, then rain, then the cold
    ///   turns it to snow and a blizzard, it clears over the snow, and a thaw
    ///   brings the first picture back.
    /// - `day`: a June day from midnight to midnight, fair, with a little
    ///   mist at dawn.
    pub fn film(&mut self, which: &str, t: f32) -> (f32, f32) {
        let ramp = |a: f32, b: f32, x: f32| ((x - a) / (b - a)).clamp(0.0, 1.0);
        let ease = |x: f32| x * x * (3.0 - 2.0 * x);
        let (month, hour, drift);
        self.mist = 0.0;
        self.fog = 0.0;
        self.rays = 0.0;
        self.wet = 0.0;
        self.ice = 0.0;
        self.snow = [0.0; BANDS];
        self.bolt = None;
        self.flash_tail = 0.0;
        match which {
            "seasons" => {
                (month, hour, drift) = (5.5 + 12.0 * t, 14.0, 0.0);
                self.now = 0.0;
                let x = month - 12.0; // months since the new year
                // Colder than the calendar's mean in the depth of winter: a dry frost.
                self.temp = Self::mean_temp(month) - 5.0 * ease(ramp(-1.2, 0.2, x)) * (1.0 - ease(ramp(2.0, 3.2, x)));
                for (i, s) in self.snow.iter_mut().enumerate() {
                    let high = i as f32;
                    let lying = ease(ramp(0.35 - 0.14 * high, 1.7 - 0.10 * high, x)) * (1.0 - ease(ramp(2.1 + 0.16 * high, 3.1 + 0.2 * high, x)));
                    *s = (26.0 + 3.0 * high) * lying;
                }
                self.ice = ease(ramp(-0.5, 0.7, x)) * (1.0 - ease(ramp(2.3, 3.2, x)));
                // The thaw leaves the ground wet.
                self.wet = 0.7 * ease(ramp(2.0, 2.6, x)) * (1.0 - ease(ramp(3.2, 3.9, x)));
            }
            "weather" => {
                // A January noon: clear and mild, cloud, rain; then the cold
                // comes down and the rain turns to snow, to a blizzard; it
                // clears over the snow, and a thaw takes the snow away, so
                // the last picture is the first again and the film loops.
                (month, hour, drift) = (0.4, 13.0, 1.0);
                let u = t / 0.8; // the storm takes the first four fifths, the thaw the rest
                let rain = ease(ramp(0.05, 0.24, u));
                let worse = ease(ramp(0.47, 0.56, u));
                let clearing = ease(ramp(0.74, 0.95, u));
                let thaw = ease(ramp(0.80, 0.97, t));
                self.now = (0.82 * rain + 0.18 * worse) * (1.0 - clearing);
                self.temp = 5.0 - 12.0 * ease(ramp(0.33, 0.45, u)) * (1.0 - ease(ramp(0.76, 0.86, t)));
                self.wet = 0.9 * ease(ramp(0.18, 0.30, u)) * (1.0 - ease(ramp(0.40, 0.50, u)))
                    + 0.8 * ease(ramp(0.80, 0.88, t)) * (1.0 - ease(ramp(0.93, 1.0, t)));
                let fallen = ease(ramp(0.40, 0.80, u)) * (1.0 - thaw);
                for (i, s) in self.snow.iter_mut().enumerate() {
                    *s = (4.0 * i as f32).min(20.0) * ease(ramp(0.0, 2.0, i as f32)) + (46.0 + 2.0 * i as f32) * fallen;
                }
                self.ice = ease(ramp(0.42, 0.62, u)) * (1.0 - ease(ramp(0.82, 0.96, t)));
            }
            _ => {
                // (The date runs back as the hour runs on, so the film's day is
                // one instant of the year: left to the calendar the moon is 12
                // degrees further along its path at the second midnight than
                // at the first, and jumped back where the film starts over.
                // For the same reason the sky is clear at both midnights:
                // the clouds have drifted on and would jump too.)
                (month, hour, drift) = (5.5 - t / 30.0, 24.0 * t, 0.6);
                self.now = 0.24 * ease(ramp(0.03, 0.2, t)) * (1.0 - ease(ramp(0.8, 0.97, t)));
                self.temp = Self::mean_temp(month) + 4.5 * ((hour - 15.0) / 24.0 * std::f32::consts::TAU).cos();
                self.mist = 0.55 * (1.0 - ((hour - 6.3) / 2.2).abs()).max(0.0);
            }
        }
        // The clouds move on a little with every picture.
        self.drift = DVec2::new(0.94, 0.34) * (40000.0 + 260000.0 * (t * drift) as f64 + if which == "weather" { 700000.0 * ramp(0.05, 0.95, t) as f64 } else { 0.0 });
        self.month = month;
        self.sun_mean_prev = self.sun_mean();
        self.light_moving = true;
        (month, hour)
    }

    /// Puts mist, fog and sun rays where they are held, if they are.
    pub fn hold(&mut self) {
        self.mist = self.held[0].unwrap_or(self.mist);
        self.fog = self.held[1].unwrap_or(self.fog);
        self.rays = self.held[2].unwrap_or(self.rays);
    }

    /// How bright the lightning is this instant, 0 to 1.
    fn flash(&self) -> f32 {
        self.bolt.map_or(0.0, |b| b.strokes.iter().map(|&(at, gain)| if b.age >= at { gain * (-(b.age - at) / 0.05).exp() } else { 0.0 }).fold(0.0, f32::max))
    }

    /// For the shaders: six rows of numbers (see `Params::wx` in gpu.rs for
    /// what each is), and the snow depth by height.
    pub fn uniforms(&self, cam: DVec3, water: f64) -> ([[f32; 4]; 7], [[f32; 4]; 4]) {
        let (base, depth) = self.base_and_depth();
        let precip = self.precip();
        let bolt = self.bolt.map_or(Vec3::ZERO, |b| (b.pos - cam).as_vec3());
        let storm = self.storm();
        let wind = 0.08 + 0.25 * self.now + 0.5 * storm; // how far rain is blown sideways per cm of fall
        let mut snow = [[0.0; 4]; 4];
        for (i, s) in self.snow.iter().enumerate() {
            snow[i / 4][i % 4] = *s;
        }
        let word = name(self.now, precip, self.snowing_at((cam.y - water) as f32), self.fog());
        let blizzard = self.blizzard_at(self.temp - LAPSE * (cam.y - water) as f32);
        let word = NAMES.iter().position(|n| *n == word).unwrap_or(0) as f32;
        (
            [
                [self.cover(), precip, (self.fog + 0.2 * precip + 0.8 * blizzard).min(1.0), self.mist],
                [self.temp, self.wet, self.ice, self.flash()],
                [(self.drift.x % 1.0e7) as f32, (self.drift.y % 1.0e7) as f32, base, depth],
                [self.kind(), table(self.now, &[(0.0, 0.8), (0.65, 1.0), (0.8, 1.4), (1.0, 1.9)]), smoothstep(0.04, 0.3, self.now) * (1.0 - smoothstep(0.5, 0.7, self.now)), self.sun_mean()],
                // (A blizzard is white, not dark: the sky's storm gloom is taken off.)
                [bolt.x, storm * (1.0 - blizzard), bolt.z, self.bolt.map_or(-1.0, |b| b.seed as f32)],
                [0.94 * wind, 0.34 * wind, self.rays, self.flash_tail],
                [self.now, word, blizzard, 0.0],
            ],
            snow,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_run_between_their_ends() {
        assert_eq!(table(-1.0, &[(0.0, 2.0), (1.0, 4.0)]), 2.0);
        assert_eq!(table(0.5, &[(0.0, 2.0), (1.0, 4.0)]), 3.0);
        assert_eq!(table(2.0, &[(0.0, 2.0), (1.0, 4.0)]), 4.0);
    }

    /// A cold, wet spell lays snow and closes the lake; a warm one clears both. Nothing jumps on the way.
    #[test]
    fn the_lake_freezes_with_the_thermometer_in_any_season() {
        for month in [0.5f32, 3.5, 6.5, 9.5] {
            let mut w = Weather::new(month, Some(12.0), Some(0.1), None);
            w.set_temp(-8.0);
            assert!(w.ice == 1.0, "month {month}: at -8 the ice is {}", w.ice);
            // And it stays, while the cold is held.
            for _ in 0..600 {
                w.update(0.1, month, Some(12.0), 0.5, DVec3::ZERO, 0.0);
            }
            assert!(w.ice == 1.0, "month {month}: a minute later the ice is {}", w.ice);
            w.set_temp(6.0);
            assert!(w.ice == 0.0, "month {month}: at +6 the ice is {}", w.ice);
        }
    }

    #[test]
    fn snow_and_ice_come_and_go_gradually() {
        let mut w = Weather::new(6.5, Some(12.0), Some(0.85), Some(-8.0));
        w.snow = [0.0; BANDS];
        w.ice = 0.0;
        let cam = DVec3::ZERO;
        let (mut last_snow, mut last_ice) = (0.0f32, 0.0f32);
        for _ in 0..(120 * 60) {
            w.update(1.0 / 60.0, 6.5, Some(12.0), 0.5, cam, 0.0);
            assert!(w.snow[0] - last_snow < 0.02 && w.ice - last_ice < 0.001, "a jump");
            (last_snow, last_ice) = (w.snow[0], w.ice);
        }
        assert!(w.snow[0] > 10.0 && w.ice > 0.5, "after two minutes of snow at -8: {} cm, ice {}", w.snow[0], w.ice);
        // Higher up it is colder: at least as much snow.
        assert!(w.snow[BANDS - 1] >= w.snow[0]);
        w.manual = Some(0.1);
        w.set_temp(14.0);
        for _ in 0..(180 * 60) {
            w.update(1.0 / 60.0, 6.5, Some(12.0), 0.5, cam, 0.0);
        }
        assert!(w.snow[0] == 0.0 && w.ice == 0.0, "after three mild minutes: {} cm, ice {}", w.snow[0], w.ice);
    }

    /// Lightning only in a storm, and the sky by itself stays within its range all year.
    #[test]
    fn the_sky_left_alone_stays_in_range() {
        for month in 0..12 {
            let mut w = Weather::new(month as f32, Some(9.0), None, None);
            for i in 0..(600 * 20) {
                let hour = (9.0 + i as f32 / 20.0 / 20.0) % 24.0;
                w.update(1.0 / 20.0, month as f32, Some(hour), 0.3, DVec3::ZERO, 0.0);
                assert!((0.0..=1.0).contains(&w.now) && w.temp > -40.0 && w.temp < 45.0);
                assert!(w.bolt.is_none() || w.now > 0.8);
            }
        }
    }
}
