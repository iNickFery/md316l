//! High-quality animation of a recorded bombardment: `movie.mp4` (1920×1080, needs `ffmpeg`)
//! and `movie.gif` (1280×720, encoded here with an optimised global palette).
//!
//! Atom positions between two recorded frames are interpolated linearly.

use crate::movie::*;
use crate::raster::*;
use std::io::Write;

type Res = Result<(), Box<dyn std::error::Error>>;

/// Super-sampling factor of the 3-D view.
const SS: usize = 2;
/// Colours (sRGB) of the display classes.
const C_FE: [u8; 3] = [128, 146, 180];
const C_NI: [u8; 3] = [188, 162, 120];
const C_CR: [u8; 3] = [104, 176, 150];
const C_DISPLACED: [u8; 3] = [255, 138, 44];
const C_SPUTTERED: [u8; 3] = [255, 62, 72];
const C_FLYING: [u8; 3] = [255, 244, 176];
const C_DIFFUSING: [u8; 3] = [255, 204, 0];
const C_TRAPPED: [u8; 3] = [46, 162, 255];
const C_VACANCY: [u8; 3] = [28, 232, 160];
const C_REFLECTED: [u8; 3] = [240, 84, 220];

const INK: [u8; 3] = [236, 241, 252];
const MUTED: [u8; 3] = [146, 160, 192];
const FAINT: [u8; 3] = [58, 72, 104];
const PANEL: [u8; 3] = [17, 24, 43];
const CARD: [u8; 3] = [25, 34, 58];

/// Counter names and colours, in the order of `Frame::counts`.
const COUNTERS: [(&str, [u8; 3]); 5] = [
    ("Implanted N", [222, 230, 248]),
    ("Trapped N", C_TRAPPED),
    ("Diffusing N", C_DIFFUSING),
    ("Reflected N", C_REFLECTED),
    ("Sputtered metal atoms", C_SPUTTERED),
];

struct Story<'a> {
    m: &'a Movie,
    /// Recorded changes of every atom: (frame index, position, class).
    keys: Vec<Vec<(u32, [f32; 3], i16)>>,
    /// Number of metal atoms in the target (identifiers below this are metal).
    n_metal: usize,
    /// First and last frame of every ion, index = ion number − 1.
    spans: Vec<(usize, usize)>,
    /// Largest value reached by any counter.
    count_max: f32,
    depth_max: f32,
    hist_max: f32,
}

const BIN: f32 = 2.5;

impl<'a> Story<'a> {
    fn new(m: &'a Movie) -> Result<Self, Box<dyn std::error::Error>> {
        if m.frames.is_empty() {
            return Err("the movie file holds no frames".into());
        }
        let mut keys = vec![Vec::new(); m.atoms.len()];
        for (k, f) in m.frames.iter().enumerate() {
            for r in &f.changes {
                keys[r[0] as usize].push((k as u32, position(r), r[4]));
            }
        }
        let n_metal = m.atoms.iter().filter(|a| a[4] != 3).count();
        let ions = m.frames.last().map(|f| f.ion as usize).unwrap_or(0);
        let mut spans = vec![(usize::MAX, 0); ions];
        for (k, f) in m.frames.iter().enumerate() {
            let s = &mut spans[f.ion as usize - 1];
            s.0 = s.0.min(k);
            s.1 = s.1.max(k);
        }
        if spans.iter().any(|s| s.0 == usize::MAX) {
            return Err("the movie file skips an ion".into());
        }
        let count_max = m.frames.iter().flat_map(|f| f.counts).max().unwrap_or(1).max(1) as f32;
        let mut story = Story { m, keys, n_metal, spans, count_max, depth_max: 10.0, hist_max: 1.0 };
        // Range of the depth histogram.
        let zs = m.size[2];
        for k in (0..m.frames.len()).step_by(7).chain([m.frames.len() - 1]) {
            let depths: Vec<f32> = (n_metal..m.atoms.len())
                .filter_map(|id| {
                    let (p, c) = story.state(id, k);
                    retained(c).then_some(zs - p[2])
                })
                .collect();
            let mut bins = [0u32; 40];
            for d in depths {
                story.depth_max = story.depth_max.max(d);
                bins[((d.max(0.0) / BIN) as usize).min(39)] += 1;
            }
            story.hist_max = story.hist_max.max(*bins.iter().max().unwrap_or(&1) as f32);
        }
        Ok(story)
    }

    /// Position and class of an atom at a recorded frame.
    fn state(&self, id: usize, frame: usize) -> ([f32; 3], i16) {
        let keys = &self.keys[id];
        let n = keys.partition_point(|k| k.0 as usize <= frame);
        if n > 0 {
            (keys[n - 1].1, keys[n - 1].2)
        } else {
            (position(&self.m.atoms[id]), if id >= self.n_metal { GONE } else { LATTICE })
        }
    }

    /// Position and class between frame `k` and the next one (fraction `a`); `None` if absent.
    fn between(&self, id: usize, k: usize, k1: usize, a: f32) -> Option<([f32; 3], i16)> {
        let (p0, c0) = self.state(id, k);
        if k1 == k || a <= 0.0 {
            return (c0 != GONE).then_some((p0, c0));
        }
        let (p1, c1) = self.state(id, k1);
        if c0 == GONE {
            return None;
        }
        let mut p = p0;
        for c in 0..3 {
            let mut d = p1[c] - p0[c];
            if c < 2 {
                // Do not interpolate across the periodic boundary.
                let l = self.m.size[c];
                d -= l * (d / l).round();
            }
            p[c] += a * d;
            if c < 2 {
                p[c] = p[c].rem_euclid(self.m.size[c]);
            }
        }
        let class = if c1 != GONE && a > 0.5 { c1 } else { c0 };
        Some((p, class))
    }

    /// Frames surrounding the time `tau` (fs after the impact of `ion`) and the fraction between them.
    fn locate(&self, ion: usize, tau: f32) -> (usize, usize, f32) {
        let (s, e) = self.spans[ion - 1];
        let t0 = (ion - 1) as f32 * self.m.window_fs;
        let rel = |k: usize| self.m.frames[k].time_fs - t0;
        let mut k = s;
        while k < e && rel(k + 1) <= tau {
            k += 1;
        }
        if k == e {
            return (e, e, 0.0);
        }
        let a = ((tau - rel(k)) / (rel(k + 1) - rel(k)).max(1e-3)).clamp(0.0, 1.0);
        (k, k + 1, a)
    }
}

fn position(r: &[i16; 5]) -> [f32; 3] {
    [r[1] as f32 / SCALE as f32, r[2] as f32 / SCALE as f32, r[3] as f32 / SCALE as f32]
}

fn retained(class: i16) -> bool {
    matches!(class, N_DIFFUSING | N_TRAPPED | N_TRAPPED_VAC)
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Intro,
    Slow,
    Lapse,
    End,
}

/// One picture of the animation.
#[derive(Clone, Copy)]
struct Shot {
    ion: usize,
    tau: f32,
    phase: Phase,
    azimuth: f32,
}

/// Sequence of pictures. `fps` pictures per second; `orbit` lets the camera swing slowly.
fn timeline(story: &Story, fps: f32, orbit: bool, pace: f32) -> Vec<Shot> {
    let window = story.m.window_fs;
    let ions = story.spans.len();
    let mut shots: Vec<Shot> = Vec::new();
    let mut push = |ion: usize, tau: f32, phase: Phase| shots.push(Shot { ion, tau, phase, azimuth: 0.0 });
    let count = |seconds: f32| (seconds * pace * fps).round().max(1.0) as usize;
    // Piecewise-linear map from video time to simulated time.
    let mut ramp = |ion: usize, parts: &[(f32, f32)], phase: Phase| {
        let mut from = 0.0;
        for &(to, seconds) in parts {
            let to = to.min(window);
            let n = count(seconds);
            for i in 0..n {
                push(ion, from + (to - from) * i as f32 / n as f32, phase);
            }
            from = to;
        }
        push(ion, window, phase);
    };
    ramp(1, &[(0.0, 1.6)], Phase::Intro);
    for ion in 1..=ions.min(3) {
        ramp(ion, &[(150.0, 3.6), (400.0, 1.6), (window, 0.9)], Phase::Slow);
    }
    for ion in 4..=ions.min(8) {
        ramp(ion, &[(200.0, 1.1), (window, 0.4)], Phase::Slow);
    }
    // Time-lapse: a few pictures per ion.
    let per_ion = (0.1 * pace * fps).round().max(1.0) as usize;
    for ion in 9..=ions {
        for i in 0..per_ion {
            let tau = if per_ion == 1 { window } else { 60.0 + (window - 60.0) * i as f32 / (per_ion - 1) as f32 };
            shots.push(Shot { ion, tau, phase: Phase::Lapse, azimuth: 0.0 });
        }
    }
    let hold = (4.0 * fps) as usize;
    for _ in 0..hold {
        shots.push(Shot { ion: ions, tau: window, phase: Phase::End, azimuth: 0.0 });
    }
    let n = shots.len() as f32;
    for (i, s) in shots.iter_mut().enumerate() {
        s.azimuth = if orbit { -30.0 + 17.0 * (i as f32 / n * std::f32::consts::TAU * 1.25).sin() } else { -28.0 };
    }
    shots
}

fn render_shot(story: &Story, fonts: &Fonts, shot: &Shot, w: usize, h: usize) -> Image {
    let m = story.m;
    let u = h as f32 / 1080.0;
    let view_w = (1360.0 * u).round() as usize;
    let mut img = Image::new(w, h);
    let mut scene = Scene::new(view_w * SS, h * SS);
    let [lx, ly, zs] = m.size;
    let ss = SS as f32;
    let top = zs + 13.0;
    let scale = 782.0 / (top + 4.0);
    let cam = Camera::orbit(
        [0.5 * lx, 0.5 * ly, 0.5 * top],
        shot.azimuth,
        15.0,
        260.0,
        scale * u * ss,
        (630.0 * u * ss, 608.0 * u * ss),
    );

    let (k, k1, a) = story.locate(shot.ion, shot.tau);
    let (start, end) = story.spans[shot.ion - 1];
    let current = story.n_metal + shot.ion - 1;

    // ---- atoms
    struct Ball {
        p: [f32; 3],
        r: f32,
        color: Rgb,
        alpha: f32,
        depth: f32,
    }
    let mut solid = Vec::new();
    let mut ghost = Vec::new();
    let mut glows: Vec<([f32; 3], f32, Rgb, f32)> = Vec::new();
    let mut hist = [0u32; 40];
    let mut flyers = Vec::new();
    let background = lin(16, 22, 40);
    for id in 0..m.atoms.len() {
        let Some((p, class)) = story.between(id, k, k1, a) else { continue };
        let species = m.atoms[id][4];
        let depth = cam.project(p).2;
        let c = |v: [u8; 3]| lin(v[0], v[1], v[2]);
        // (radius, colour, opacity, emissive halo)
        let (r, color, alpha, halo) = match class {
            LATTICE => {
                let base = c(match species {
                    0 => C_FE,
                    1 => C_NI,
                    _ => C_CR,
                });
                // Far atoms fade into the background.
                let fog = ((depth - (cam.distance - 24.0)) / 48.0).clamp(0.0, 1.0) * 0.62;
                let col: Rgb = std::array::from_fn(|i| base[i] + (background[i] - base[i]) * fog);
                if p[2] > zs - 1.0 { (0.76, col, 0.52, 0.0) } else { (0.52, col, 0.21, 0.0) }
            }
            DISPLACED => {
                let old = story.state(id, start).1 == DISPLACED;
                if old {
                    (0.46, c([158, 96, 64]), 0.30, 0.0)
                } else {
                    (0.88, c(C_DISPLACED), 1.0, 0.16)
                }
            }
            SPUTTERED => (1.05, c(C_SPUTTERED), 1.0, 0.45),
            N_FLYING | N_SURFACE => (1.00, c(C_FLYING), 1.0, 0.9),
            N_DIFFUSING => (0.95, c(C_DIFFUSING), 1.0, 0.4),
            N_TRAPPED => (0.95, c(C_TRAPPED), 1.0, 0.22),
            N_TRAPPED_VAC => (0.95, c(C_VACANCY), 1.0, 0.22),
            N_LEAVING => (1.00, c(C_REFLECTED), 1.0, 0.5),
            _ => continue,
        };
        if retained(class) {
            hist[(((zs - p[2]).max(0.0) / BIN) as usize).min(39)] += 1;
        }
        if matches!(class, SPUTTERED | N_LEAVING) {
            flyers.push((id, p, color));
        }
        if halo > 0.0 {
            let pulse = if id == current && class == N_FLYING { 3.2 } else { 2.4 };
            glows.push((p, r * pulse, color, halo * 0.42));
        }
        let ball = Ball { p, r, color, alpha, depth };
        if alpha >= 1.0 {
            solid.push((ball, halo));
        } else {
            ghost.push(ball);
        }
    }
    for (b, halo) in &solid {
        scene.sphere(&cam, b.p, b.r, b.color, 1.0, 0.55 * halo);
    }

    // ---- simulation box
    let corner = |i: usize, z: f32| -> [f32; 3] {
        let (x, y) = [(0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly)][i % 4];
        [x, y, z]
    };
    let frame_colour = lin(92, 116, 170);
    for i in 0..4 {
        scene.line(&cam, corner(i, 0.0), corner(i + 1, 0.0), 1.4 * u * ss, frame_colour, 0.55);
        scene.line(&cam, corner(i, zs), corner(i + 1, zs), 2.0 * u * ss, lin(150, 180, 235), 0.75);
        scene.line(&cam, corner(i, 0.0), corner(i, zs), 1.4 * u * ss, frame_colour, 0.45);
    }
    ghost.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    for b in &ghost {
        scene.sphere(&cam, b.p, b.r, b.color, b.alpha, 0.0);
    }

    // ---- paths: the current ion and every atom that is leaving
    let path = |id: usize, from: usize, now: [f32; 3]| -> Vec<[f32; 3]> {
        let mut v: Vec<[f32; 3]> = (from..=k)
            .filter_map(|j| {
                let (p, c) = story.state(id, j);
                (c != GONE).then_some(p)
            })
            .collect();
        v.push(now);
        v
    };
    let mut trail = |points: &[[f32; 3]], color: Rgb, width: f32, strength: f32| {
        let n = points.len();
        for i in 1..n {
            let (p, q) = (points[i - 1], points[i]);
            if (p[0] - q[0]).abs() > 0.5 * lx || (p[1] - q[1]).abs() > 0.5 * ly {
                continue;
            }
            let fade = 0.18 + 0.82 * i as f32 / (n - 1) as f32;
            scene.line(&cam, p, q, width * u * ss, color, strength * fade);
        }
    };
    if matches!(shot.phase, Phase::Slow | Phase::Intro) {
        if let Some((p, class)) = story.between(current, k, k1, a) {
            let col = if class == N_LEAVING { lin(240, 84, 220) } else { lin(255, 236, 150) };
            trail(&path(current, start, p), col, 3.2, 0.95);
        }
        for &(id, p, color) in &flyers {
            if id != current {
                trail(&path(id, k.saturating_sub(5).max(start), p), color, 2.2, 0.6);
            }
        }
    }
    for (p, r, color, strength) in glows {
        scene.glow(&cam, p, r, color, strength);
    }
    scene.resolve(SS, &mut img, 0);

    // ---- text and graphs
    let s = |v: f32| v * u;
    img.rect(view_w as f32, 0.0, (w - view_w) as f32, h as f32, 0.0, PANEL, 1.0);
    img.rect(view_w as f32, 0.0, s(2.0), h as f32, 0.0, FAINT, 1.0);
    let ions = story.spans.len();
    img.text(fonts, true, "Nitrogen ion implantation into 316L stainless steel", s(36.0), s(58.0), s(40.0), INK, Align::Left);
    let sub = format!(
        "Molecular dynamics  ·  N⁺ {:.0} eV, {:.0}° from normal  ·  {:.0} K  ·  Fe–Cr–Ni, {} atoms",
        m.energy_ev, m.angle_deg, m.temperature, story.n_metal
    );
    img.text(fonts, false, &sub, s(36.0), s(94.0), s(23.0), MUTED, Align::Left);

    let (badge, badge_colour) = match shot.phase {
        Phase::Intro => ("EQUILIBRATED TARGET", [120, 190, 255]),
        Phase::Slow => ("SLOW MOTION  ·  collision cascade", C_FLYING),
        Phase::Lapse => ("TIME-LAPSE  ·  dose build-up", C_VACANCY),
        Phase::End => ("END OF BOMBARDMENT", C_VACANCY),
    };
    img.rect(s(36.0), s(116.0), s(414.0), s(44.0), s(22.0), CARD, 0.92);
    img.dot(s(60.0), s(138.0), s(7.0), badge_colour);
    img.text(fonts, true, badge, s(78.0), s(145.0), s(21.0), INK, Align::Left);

    // Legend.
    let legend: [(&str, [u8; 3], f32); 10] = [
        ("Fe", C_FE, 7.0),
        ("Cr", C_CR, 7.0),
        ("Ni", C_NI, 7.0),
        ("displaced metal", C_DISPLACED, 9.0),
        ("sputtered metal", C_SPUTTERED, 10.0),
        ("N in flight", C_FLYING, 10.0),
        ("N trapped", C_TRAPPED, 10.0),
        ("N trapped at vacancy", C_VACANCY, 10.0),
        ("N diffusing", C_DIFFUSING, 10.0),
        ("N reflected", C_REFLECTED, 10.0),
    ];
    for (i, (name, col, r)) in legend.iter().enumerate() {
        let y = s(702.0 + 35.0 * i as f32);
        img.dot(s(50.0), y, s(*r), *col);
        img.text(fonts, false, name, s(70.0), y + s(7.0), s(21.0), INK, Align::Left);
    }

    // Depth ruler at the left-most vertical edge of the box.
    let left = (0..4)
        .map(|i| (cam.project(corner(i, 0.5 * zs)).0, i))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|v| v.1)
        .unwrap_or(0);
    let mut d = 0.0;
    while d <= zs {
        let (x, y, _) = cam.project(corner(left, zs - d));
        let (x, y) = (x / ss, y / ss);
        img.polyline(&[(x - s(10.0), y), (x - s(2.0), y)], s(2.0), MUTED, 1.0);
        img.text(fonts, false, &format!("{d:.0}"), x - s(16.0), y + s(6.0), s(19.0), MUTED, Align::Right);
        d += 10.0;
    }
    let (x, y, _) = cam.project(corner(left, zs));
    img.text(fonts, false, "depth (Å)", x / ss - s(8.0), y / ss - s(18.0), s(19.0), MUTED, Align::Right);

    // Depth histogram sharing the vertical axis of the box.
    let hx = s(1075.0);
    let hw = s(232.0);
    let y_of = |d: f32| cam.project([0.5 * lx, 0.5 * ly, zs - d]).1 / ss;
    img.text(fonts, true, "Retained N", hx, y_of(0.0) - s(46.0), s(23.0), INK, Align::Left);
    img.text(fonts, false, "count per 2.5 Å of depth", hx, y_of(0.0) - s(19.0), s(18.0), MUTED, Align::Left);
    let bins = ((story.depth_max / BIN).ceil() as usize + 1).min(40);
    for (i, &n) in hist.iter().take(bins).enumerate() {
        let (y0, y1) = (y_of(i as f32 * BIN), y_of((i + 1) as f32 * BIN));
        let len = hw * n as f32 / story.hist_max;
        if n > 0 {
            img.rect(hx, y0 + s(1.0), len.max(s(3.0)), (y1 - y0 - s(2.0)).max(1.0), s(3.0), C_TRAPPED, 0.9);
            img.text(fonts, false, &n.to_string(), hx + len.max(s(3.0)) + s(8.0), 0.5 * (y0 + y1) + s(6.0), s(17.0), MUTED, Align::Left);
        }
    }
    img.polyline(&[(hx, y_of(0.0)), (hx, y_of(bins as f32 * BIN))], s(2.0), FAINT, 1.0);
    let mut d = 0.0;
    while d <= bins as f32 * BIN {
        img.text(fonts, false, &format!("{d:.0}"), hx - s(10.0), y_of(d) + s(6.0), s(17.0), MUTED, Align::Right);
        d += 10.0;
    }

    // ---- right panel
    let px = view_w as f32 + s(32.0);
    let pw = s(496.0);
    img.text(fonts, false, "ION", px, s(48.0), s(18.0), MUTED, Align::Left);
    let tw = img.text(fonts, true, &shot.ion.to_string(), px, s(104.0), s(62.0), INK, Align::Left);
    img.text(fonts, false, &format!("of {ions}"), px + tw + s(10.0), s(104.0), s(24.0), MUTED, Align::Left);
    img.text(fonts, false, "TIME AFTER IMPACT", px + pw, s(48.0), s(18.0), MUTED, Align::Right);
    let tau_text = if shot.phase == Phase::Intro { "—".to_string() } else { format!("{:.0} fs", shot.tau) };
    img.text(fonts, true, &tau_text, px + pw, s(104.0), s(46.0), INK, Align::Right);
    // Ions whose arrival has already happened.
    let arrived = if shot.phase == Phase::Intro { 0 } else { shot.ion };
    let area = (lx * ly) as f64 * 1e-16;
    let t_total = (shot.ion - 1) as f32 * m.window_fs + shot.tau;
    let info = format!(
        "Fluence {:.2} × 10¹⁴ ions/cm²   ·   simulated {:.1} ps",
        arrived as f64 / area / 1e14,
        if shot.phase == Phase::Intro { 0.0 } else { t_total / 1000.0 }
    );
    img.text(fonts, false, &info, px, s(144.0), s(20.0), MUTED, Align::Left);

    // Counters. A window's final values are those of the first frame after it.
    let at = if shot.tau >= m.window_fs { (end + 1).min(m.frames.len() - 1) } else { k };
    let counts = if shot.phase == Phase::Intro { [0; 5] } else { m.frames[at].counts };
    for (i, (name, col)) in COUNTERS.iter().enumerate() {
        let y = s(166.0 + 62.0 * i as f32);
        img.rect(px, y, pw, s(54.0), s(10.0), CARD, 1.0);
        img.rect(px + s(14.0), y + s(13.0), s(6.0), s(28.0), s(3.0), *col, 1.0);
        img.text(fonts, false, name, px + s(34.0), y + s(35.0), s(23.0), INK, Align::Left);
        img.text(fonts, true, &counts[i].to_string(), px + pw - s(18.0), y + s(39.0), s(34.0), INK, Align::Right);
    }

    // Running coefficients (per ion that has completed its window).
    let done = if shot.tau >= m.window_fs { shot.ion } else { shot.ion - 1 };
    let ratio = |n: u16| if done >= 8 { format!("{:.2}", n as f32 / done as f32) } else { "—".into() };
    for (i, (label, value)) in [
        ("Reflection coefficient R", ratio(counts[3])),
        ("Sputtering yield Y", ratio(counts[4])),
    ]
    .iter()
    .enumerate()
    {
        let x = px + s(254.0) * i as f32;
        img.rect(x, s(488.0), s(242.0), s(88.0), s(10.0), CARD, 1.0);
        img.text(fonts, false, label, x + s(14.0), s(516.0), s(18.0), MUTED, Align::Left);
        img.text(fonts, true, value, x + s(14.0), s(562.0), s(38.0), INK, Align::Left);
    }

    // Counter history.
    img.text(fonts, true, "Counts versus simulated time", px, s(628.0), s(23.0), INK, Align::Left);
    let (gx, gy, gw, gh) = (px + s(52.0), s(992.0), pw - s(64.0), s(330.0));
    let t_end = m.frames.last().map(|f| f.time_fs).unwrap_or(1.0).max(1.0);
    let step = nice_step(story.count_max / 4.0);
    let y_max = (story.count_max / step).ceil() * step;
    let mut v = 0.0;
    while v <= y_max + 0.5 {
        let y = gy - v / y_max * gh;
        img.polyline(&[(gx, y), (gx + gw, y)], s(1.0), FAINT, if v == 0.0 { 1.0 } else { 0.6 });
        img.text(fonts, false, &format!("{v:.0}"), gx - s(10.0), y + s(6.0), s(17.0), MUTED, Align::Right);
        v += step;
    }
    let x_step = nice_step(t_end / 1000.0 / 5.0);
    let mut t = 0.0;
    while t <= t_end / 1000.0 + 1e-3 {
        let x = gx + t / (t_end / 1000.0) * gw;
        img.text(fonts, false, &format!("{t:.0}"), x, gy + s(26.0), s(17.0), MUTED, Align::Center);
        t += x_step;
    }
    img.text(fonts, false, "time (ps)", gx + 0.5 * gw, gy + s(52.0), s(18.0), MUTED, Align::Center);
    if shot.phase != Phase::Intro {
        let last = if shot.phase == Phase::End { m.frames.len() - 1 } else { at };
        for (j, (_, col)) in COUNTERS.iter().enumerate() {
            let mut line: Vec<(f32, f32)> = Vec::new();
            for f in &m.frames[..=last] {
                let p = (gx + f.time_fs / t_end * gw, gy - f.counts[j] as f32 / y_max * gh);
                // One point per half pixel is enough.
                if line.last().is_none_or(|q| p.0 - q.0 >= 0.6 || (p.1 - q.1).abs() >= 0.6) {
                    line.push(p);
                }
            }
            // Implanted is drawn wide so that it stays visible under the trapped curve.
            img.polyline(&line, s(if j == 0 { 6.0 } else { 2.6 }), *col, if j == 0 { 0.75 } else { 1.0 });
            if let Some(&(x, y)) = line.last() {
                img.dot(x, y, s(if j == 0 { 6.5 } else { 4.5 }), *col);
            }
        }
    }
    img.text(
        fonts,
        false,
        "One target; ions arrive one after another (flux is not physical)",
        px,
        s(1064.0),
        s(16.0),
        MUTED,
        Align::Left,
    );
    img
}

fn nice_step(raw: f32) -> f32 {
    let p = 10f32.powf(raw.max(1.0).log10().floor());
    [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * p).find(|&v| v >= raw).unwrap_or(10.0 * p)
}

/// Renders the pictures on several threads and hands them over in order.
fn render_all(
    story: &Story,
    fonts: &Fonts,
    shots: &[Shot],
    (w, h): (usize, usize),
    mut sink: impl FnMut(usize, Image) -> Res,
) -> Res {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8);
    for (c, chunk) in shots.chunks(threads).enumerate() {
        let images: Vec<Image> = std::thread::scope(|scope| {
            let jobs: Vec<_> = chunk.iter().map(|s| scope.spawn(move || render_shot(story, fonts, s, w, h))).collect();
            jobs.into_iter().map(|j| j.join().expect("render thread")).collect()
        });
        for (i, img) in images.into_iter().enumerate() {
            sink(c * threads + i, img)?;
        }
    }
    Ok(())
}

fn write_mp4(story: &Story, fonts: &Fonts, path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    const FPS: u32 = 30;
    let (w, h) = (1920, 1080);
    let child = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{w}x{h}"), "-r", &FPS.to_string(), "-i", "-"])
        .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"])
        .args(["-c:v", "libx264", "-preset", "slow", "-crf", "18"])
        .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
        .args(["-movflags", "+faststart", path])
        .stdin(std::process::Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    let mut pipe = child.stdin.take().ok_or("no pipe to ffmpeg")?;
    let shots = timeline(story, FPS as f32, true, 1.0);
    render_all(story, fonts, &shots, (w, h), |_, img| Ok(pipe.write_all(&img.data)?))?;
    drop(pipe);
    if !child.wait()?.success() {
        return Err("ffmpeg failed".into());
    }
    Ok(true)
}

// ---------------------------------------------------------------- GIF

/// Median-cut palette of at most `n` colours from a histogram with 6 bits per channel.
fn median_cut(hist: &[u32], n: usize) -> Vec<[u8; 3]> {
    let expand = |v: usize| ((v << 2) | (v >> 4)) as u8;
    let entries: Vec<([u8; 3], u64)> = hist
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(i, &c)| ([expand(i >> 12), expand((i >> 6) & 63), expand(i & 63)], c as u64))
        .collect();
    // Square-root weighting keeps small bright objects from being swamped by the background.
    let weight = |c: u64| (c as f64).sqrt();
    let mut boxes = vec![entries];
    while boxes.len() < n {
        let spread = |b: &Vec<([u8; 3], u64)>| -> (f64, usize) {
            let mut best = (0.0, 0);
            for (k, perception) in [(0usize, 1.0), (1, 1.4), (2, 0.8)] {
                let lo = b.iter().map(|e| e.0[k]).min().unwrap_or(0);
                let hi = b.iter().map(|e| e.0[k]).max().unwrap_or(0);
                let s = (hi - lo) as f64 * perception;
                if s > best.0 {
                    best = (s, k);
                }
            }
            (best.0 * b.iter().map(|e| weight(e.1)).sum::<f64>().sqrt(), best.1)
        };
        let Some((i, (score, axis))) = boxes
            .iter()
            .map(spread)
            .enumerate()
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
        else {
            break;
        };
        if score <= 0.0 {
            break;
        }
        let mut b = boxes.swap_remove(i);
        b.sort_by_key(|e| e.0[axis]);
        let half = b.iter().map(|e| weight(e.1)).sum::<f64>() * 0.5;
        let mut acc = 0.0;
        let mut cut = 1;
        for (j, e) in b.iter().enumerate() {
            acc += weight(e.1);
            if acc >= half {
                cut = (j + 1).clamp(1, b.len() - 1);
                break;
            }
        }
        let rest = b.split_off(cut);
        boxes.push(b);
        boxes.push(rest);
    }
    boxes
        .iter()
        .map(|b| {
            let total: u64 = b.iter().map(|e| e.1).sum();
            std::array::from_fn(|k| {
                (b.iter().map(|e| e.0[k] as u64 * e.1).sum::<u64>() as f64 / total.max(1) as f64).round() as u8
            })
        })
        .collect()
}

fn distance(a: [i32; 3], b: [u8; 3]) -> i32 {
    let d = [a[0] - b[0] as i32, a[1] - b[1] as i32, a[2] - b[2] as i32];
    2 * d[0] * d[0] + 4 * d[1] * d[1] + 3 * d[2] * d[2]
}

fn write_gif(story: &Story, fonts: &Fonts, path: &str) -> Res {
    const FPS: f32 = 20.0;
    const TRANSPARENT: u8 = 255;
    let (w, h) = (1280usize, 720usize);
    let mut shots = timeline(story, FPS, false, 0.62);
    // The final still picture is shown once with a long delay.
    while shots.len() > 1 && shots[shots.len() - 2].phase == Phase::End {
        shots.pop();
    }

    // Palette from a sample of the pictures, with the legend colours reserved.
    let sample: Vec<Shot> = shots.iter().step_by((shots.len() / 24).max(1)).chain(shots.last()).copied().collect();
    let mut hist = vec![0u32; 1 << 18];
    render_all(story, fonts, &sample, (w, h), |_, img| {
        for p in img.data.chunks_exact(3) {
            hist[(p[0] as usize >> 2) << 12 | (p[1] as usize >> 2) << 6 | (p[2] as usize >> 2)] += 1;
        }
        Ok(())
    })?;
    let fixed = [
        INK, MUTED, PANEL, CARD, C_FE, C_NI, C_CR, C_DISPLACED, C_SPUTTERED, C_FLYING, C_DIFFUSING, C_TRAPPED,
        C_VACANCY, C_REFLECTED, COUNTERS[0].1,
    ];
    let mut palette = median_cut(&hist, TRANSPARENT as usize - fixed.len());
    palette.extend(fixed);
    palette.resize(TRANSPARENT as usize, [0, 0, 0]);
    let mut lut = vec![0u8; 1 << 18];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = [(i >> 12) as i32 * 4 + 2, ((i >> 6) & 63) as i32 * 4 + 2, (i & 63) as i32 * 4 + 2];
        *slot = (0..palette.len()).min_by_key(|&j| distance(c, palette[j])).unwrap_or(0) as u8;
    }
    let mut flat: Vec<u8> = palette.iter().flatten().copied().collect();
    flat.extend([0, 0, 0]);

    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = gif::Encoder::new(file, w as u16, h as u16, &flat)?;
    enc.set_repeat(gif::Repeat::Infinite)?;
    // 8×8 ordered dither: stable from frame to frame, so unchanged areas stay unchanged.
    const BAYER: [[i32; 8]; 8] = [
        [0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26], [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22], [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21],
    ];
    let mut shown = vec![TRANSPARENT; w * h];
    let n = shots.len();
    render_all(story, fonts, &shots, (w, h), |i, img| {
        let mut idx = vec![0u8; w * h];
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                let o = y * w + x;
                let p = &img.data[3 * o..3 * o + 3];
                let c = [p[0] as i32, p[1] as i32, p[2] as i32];
                let look = |c: [i32; 3]| {
                    let q = c.map(|v| (v.clamp(0, 255) >> 2) as usize);
                    lut[q[0] << 12 | q[1] << 6 | q[2]]
                };
                let mut j = look(c);
                // Dither only where the palette cannot match the colour closely.
                if distance(c, palette[j as usize]) > 30 {
                    let d = (BAYER[y % 8][x % 8] - 32) * 7 / 64;
                    j = look(c.map(|v| v + d));
                }
                if j != shown[o] {
                    idx[o] = j;
                    shown[o] = j;
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x + 1);
                    y1 = y1.max(y + 1);
                } else {
                    idx[o] = TRANSPARENT;
                }
            }
        }
        if x1 <= x0 {
            (x0, y0, x1, y1) = (0, 0, 1, 1);
        }
        let (fw, fh) = (x1 - x0, y1 - y0);
        let mut buffer = Vec::with_capacity(fw * fh);
        for y in y0..y1 {
            buffer.extend_from_slice(&idx[y * w + x0..y * w + x1]);
        }
        enc.write_frame(&gif::Frame {
            delay: if i + 1 == n { 400 } else if i == 0 { 5 } else { (100.0 / FPS) as u16 },
            dispose: gif::DisposalMethod::Keep,
            transparent: Some(TRANSPARENT),
            left: x0 as u16,
            top: y0 as u16,
            width: fw as u16,
            height: fh as u16,
            buffer: std::borrow::Cow::Owned(buffer),
            ..Default::default()
        })?;
        Ok(())
    })?;
    Ok(())
}

/// Writes `movie.gif` and, if `ffmpeg` is installed, `movie.mp4` into `dir`.
pub fn render(m: &Movie, dir: &str) -> Res {
    let story = Story::new(m)?;
    let fonts = Fonts::load();
    let report = |name: &str| {
        let path = format!("{dir}/{name}");
        let mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
        println!("Animation:          {path}  ({mb:.1} MB)");
    };
    write_gif(&story, &fonts, &format!("{dir}/movie.gif"))?;
    report("movie.gif");
    if write_mp4(&story, &fonts, &format!("{dir}/movie.mp4"))? {
        report("movie.mp4");
    } else {
        println!("ffmpeg not found: movie.mp4 was skipped");
    }
    Ok(())
}

/// Writes single pictures (PNG) at the given fractions of the video, for inspection.
pub fn stills(m: &Movie, dir: &str, picks: &[f32]) -> Res {
    let story = Story::new(m)?;
    let fonts = Fonts::load();
    let shots = timeline(&story, 30.0, true, 1.0);
    for (i, &f) in picks.iter().enumerate() {
        let shot = shots[((shots.len() - 1) as f32 * f.clamp(0.0, 1.0)) as usize];
        let img = render_shot(&story, &fonts, &shot, 1920, 1080);
        let path = format!("{dir}/still_{i}.png");
        image::save_buffer(&path, &img.data, 1920, 1080, image::ColorType::Rgb8)?;
    }
    Ok(())
}
