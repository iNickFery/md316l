//! Graphical output: records the atoms of one target during the bombardment and turns the
//! recording into an interactive 3-D viewer (`viewer.html`) and animations (see `film.rs`).
//!
//! Recording only reads the system, so it does not change the simulated trajectory.

use crate::analysis::State;
use crate::system::System;
use crate::units::*;
use std::collections::HashMap;

type Res = Result<(), Box<dyn std::error::Error>>;

/// Number of ions recorded with fine time resolution.
const DETAILED_IONS: usize = 30;
/// The first ions are recorded finely enough for slow motion.
const SLOW_IONS: usize = 8;
/// Positions are stored as 16-bit integers in units of 0.01 Å.
pub const SCALE: f64 = 100.0;

// Display classes of an atom.
pub const LATTICE: i16 = 0;
pub const DISPLACED: i16 = 1;
pub const SPUTTERED: i16 = 2;
pub const N_FLYING: i16 = 3;
pub const N_DIFFUSING: i16 = 4;
pub const N_TRAPPED: i16 = 5;
pub const N_TRAPPED_VAC: i16 = 6;
pub const N_LEAVING: i16 = 7;
pub const N_SURFACE: i16 = 8;
pub const GONE: i16 = 9;

/// Record of one atom: identifier, position, class.
type Record = [i16; 5];

pub struct Frame {
    pub time_fs: f32,
    pub ion: u16,
    /// implanted, trapped, diffusing, reflected, sputtered
    pub counts: [u16; 5],
    pub changes: Vec<Record>,
}

pub struct Movie {
    /// Box edge in x and y, height of the surface (Å).
    pub size: [f32; 3],
    pub energy_ev: f32,
    pub angle_deg: f32,
    pub temperature: f32,
    pub window_fs: f32,
    pub atoms: Vec<Record>,
    pub frames: Vec<Frame>,
}

/// An escaped atom, shown in free flight until it is far above the surface.
struct Ghost {
    id: usize,
    pos: V3,
    vel: V3,
    since_fs: f64,
    class: i16,
}

pub struct Recorder {
    pub movie: Movie,
    /// Last stored position and class of every atom.
    last: Vec<(V3, i16)>,
    initial: Vec<V3>,
    ghosts: Vec<Ghost>,
    n_class: HashMap<usize, i16>,
    /// Times (fs after impact) still to be recorded in the current impact window.
    pending: Vec<f64>,
}

fn pack(id: usize, p: &V3, class: i16) -> Record {
    let q = |x: f64| (x * SCALE).round().clamp(-32000.0, 32000.0) as i16;
    [id as i16, q(p[0]), q(p[1]), q(p[2]), class]
}

fn wrapped(s: &System, p: &V3) -> V3 {
    [p[0].rem_euclid(s.box_len[0]), p[1].rem_euclid(s.box_len[1]), p[2]]
}

impl Recorder {
    pub fn new(s: &System, z_surf: f64, energy: f64, angle: f64, temp: f64, window_fs: f64) -> Self {
        let n = s.id.iter().max().map(|m| m + 1).unwrap_or(0);
        let mut last = vec![([0.0; 3], GONE); n];
        let mut atoms = vec![[0i16; 5]; n];
        let mut initial = vec![[0.0; 3]; n];
        for i in 0..s.len() {
            let p = wrapped(s, &s.pos[i]);
            last[s.id[i]] = (p, LATTICE);
            initial[s.id[i]] = p;
            atoms[s.id[i]] = pack(s.id[i], &p, s.kind[i] as i16);
        }
        let movie = Movie {
            size: [s.box_len[0] as f32, s.box_len[1] as f32, z_surf as f32],
            energy_ev: energy as f32,
            angle_deg: angle as f32,
            temperature: temp as f32,
            window_fs: window_fs as f32,
            atoms,
            frames: Vec::new(),
        };
        Recorder { movie, last, initial, ghosts: vec![], n_class: HashMap::new(), pending: vec![] }
    }

    /// Prepares the recording times of the next impact window.
    pub fn start_ion(&mut self, ion: usize) {
        let window = self.movie.window_fs as f64;
        let mut times = Vec::new();
        if ion <= SLOW_IONS {
            let mut t = 0.0;
            while t < window {
                times.push(t);
                t += if t < 120.0 { 2.0 } else if t < 400.0 { 6.0 } else { 40.0 };
            }
        } else if ion <= DETAILED_IONS {
            let mut t = 0.0;
            while t < window {
                times.push(t);
                t += if t < 100.0 { 5.0 } else if t < 400.0 { 15.0 } else { 100.0 };
            }
        } else {
            times.extend([0.0, 50.0, 100.0, 200.0, 400.0, 800.0].iter().filter(|&&t| t < window));
        }
        times.push(window);
        times.reverse();
        self.pending = times;
    }

    pub fn set_n_state(&mut self, atom_id: usize, state: State) {
        let class = match state {
            State::InFlight => N_FLYING,
            State::Adsorbed => N_SURFACE,
            State::Diffusing => N_DIFFUSING,
            State::TrappedLattice => N_TRAPPED,
            State::TrappedVacancy => N_TRAPPED_VAC,
            State::Reflected | State::Desorbed => N_LEAVING,
            State::Transmitted => GONE,
        };
        self.n_class.insert(atom_id, class);
    }

    pub fn escaped(&mut self, id: usize, species: u8, pos: V3, vel: V3, top: bool, now_fs: f64) {
        let class = if !top { GONE } else if species == N { N_LEAVING } else { SPUTTERED };
        self.ghosts.push(Ghost { id, pos, vel, since_fs: now_fs, class });
    }

    /// Stores a last frame with the final classification of all atoms.
    pub fn finish(&mut self, s: &System, now_fs: f64, ion: usize, counts: [u16; 5]) {
        self.pending = vec![0.0];
        self.observe(s, 0.0, now_fs, ion, counts);
    }

    /// Stores a frame if a recording time has been reached.
    pub fn observe(&mut self, s: &System, t_in_window: f64, now_fs: f64, ion: usize, counts: [u16; 5]) {
        let mut due = false;
        while self.pending.last().is_some_and(|&t| t_in_window >= t - 1e-6) {
            self.pending.pop();
            due = true;
        }
        if !due {
            return;
        }
        let z_surf = self.movie.size[2] as f64;
        let mut changes = Vec::new();
        for i in 0..s.len() {
            let id = s.id[i];
            if id >= self.last.len() {
                self.last.resize(id + 1, ([0.0; 3], GONE));
                self.movie.atoms.resize(id + 1, [0, 0, 0, 0, -1]);
                self.initial.resize(id + 1, [0.0; 3]);
            }
            if self.movie.atoms[id][4] == -1 || (s.kind[i] == N && self.movie.atoms[id][4] != N as i16) {
                // First appearance of an ion: hidden until its first change record.
                self.movie.atoms[id] = [id as i16, 0, 0, 0, N as i16];
            }
            let p = wrapped(s, &s.pos[i]);
            let class = if s.kind[i] == N {
                *self.n_class.get(&id).unwrap_or(&N_FLYING)
            } else if p[2] > z_surf + 2.5 && s.vel[i][2] > 0.0 {
                SPUTTERED
            } else {
                let d = s.delta(&p, &self.initial[id]);
                let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                // Hysteresis avoids flicker at the threshold.
                let limit: f64 = if self.last[id].1 == DISPLACED { 1.2 } else { 1.5 };
                if d2 > limit * limit { DISPLACED } else { LATTICE }
            };
            let (q, old) = self.last[id];
            let d = s.delta(&p, &q);
            let moved = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let threshold: f64 = if class == LATTICE { 0.65 } else { 0.3 };
            if class != old || moved > threshold * threshold {
                self.last[id] = (p, class);
                changes.push(pack(id, &p, class));
            }
        }
        // Free flight of the atoms that have left the target.
        let mut ghosts = std::mem::take(&mut self.ghosts);
        ghosts.retain(|g| {
            let dt = now_fs - g.since_fs;
            let p: V3 = std::array::from_fn(|k| g.pos[k] + g.vel[k] * dt);
            let p = wrapped(s, &p);
            let alive = g.class != GONE && p[2] < z_surf + 28.0 && dt < 600.0;
            let class = if alive { g.class } else { GONE };
            self.last[g.id] = (p, class);
            changes.push(pack(g.id, &p, class));
            alive
        });
        self.ghosts = ghosts;
        self.movie.frames.push(Frame { time_fs: now_fs as f32, ion: ion as u16, counts, changes });
    }
}

// ---------------------------------------------------------------- file format

const MAGIC: &[u8; 8] = b"MD316MV1";

impl Movie {
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut b: Vec<u8> = MAGIC.to_vec();
        for v in [self.size[0], self.size[1], self.size[2], self.energy_ev, self.angle_deg, self.temperature, self.window_fs] {
            b.extend(v.to_le_bytes());
        }
        let rec = |b: &mut Vec<u8>, r: &Record| r.iter().for_each(|v| b.extend(v.to_le_bytes()));
        b.extend((self.atoms.len() as u32).to_le_bytes());
        self.atoms.iter().for_each(|r| rec(&mut b, r));
        b.extend((self.frames.len() as u32).to_le_bytes());
        for f in &self.frames {
            b.extend(f.time_fs.to_le_bytes());
            b.extend(f.ion.to_le_bytes());
            f.counts.iter().for_each(|c| b.extend(c.to_le_bytes()));
            b.extend((f.changes.len() as u32).to_le_bytes());
            f.changes.iter().for_each(|r| rec(&mut b, r));
        }
        std::fs::write(path, b)
    }

    pub fn load(path: &str) -> Result<Movie, Box<dyn std::error::Error>> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let s = data.get(at..at + n).ok_or("truncated movie file")?;
            at += n;
            Ok(s)
        };
        if take(8)? != MAGIC {
            return Err("not a md316l movie file".into());
        }
        macro_rules! read {
            ($t:ty) => {
                <$t>::from_le_bytes(take(std::mem::size_of::<$t>())?.try_into()?)
            };
        }
        let h: [f32; 7] = [read!(f32), read!(f32), read!(f32), read!(f32), read!(f32), read!(f32), read!(f32)];
        let na = read!(u32) as usize;
        let mut atoms = Vec::with_capacity(na);
        for _ in 0..na {
            atoms.push([read!(i16), read!(i16), read!(i16), read!(i16), read!(i16)]);
        }
        let nf = read!(u32) as usize;
        let mut frames = Vec::with_capacity(nf);
        for _ in 0..nf {
            let time_fs = read!(f32);
            let ion = read!(u16);
            let counts = [read!(u16), read!(u16), read!(u16), read!(u16), read!(u16)];
            let n = read!(u32) as usize;
            let mut changes = Vec::with_capacity(n);
            for _ in 0..n {
                changes.push([read!(i16), read!(i16), read!(i16), read!(i16), read!(i16)]);
            }
            frames.push(Frame { time_fs, ion, counts, changes });
        }
        Ok(Movie {
            size: [h[0], h[1], h[2]], energy_ev: h[3], angle_deg: h[4], temperature: h[5], window_fs: h[6], atoms, frames,
        })
    }
}

// ---------------------------------------------------------------- HTML viewer

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = c.iter().enumerate().fold(0u32, |v, (i, &b)| v | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { T[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

fn write_html(m: &Movie, path: &str) -> Res {
    let bytes = |r: &mut dyn Iterator<Item = &Record>| -> Vec<u8> { r.flatten().flat_map(|v| v.to_le_bytes()).collect() };
    let atoms = base64(&bytes(&mut m.atoms.iter()));
    let changes = base64(&bytes(&mut m.frames.iter().flat_map(|f| f.changes.iter())));
    let frames: Vec<String> = m
        .frames
        .iter()
        .map(|f| {
            let c = f.counts;
            format!("[{:.0},{},{},{},{},{},{},{}]", f.time_fs, f.ion, f.changes.len(), c[0], c[1], c[2], c[3], c[4])
        })
        .collect();
    let json = format!(
        "{{\"lx\":{:.3},\"ly\":{:.3},\"zs\":{:.3},\"energy\":{},\"angle\":{},\"temp\":{},\"detailed\":{DETAILED_IONS},\"atoms\":\"{atoms}\",\"changes\":\"{changes}\",\"frames\":[{}]}}",
        m.size[0], m.size[1], m.size[2], m.energy_ev, m.angle_deg, m.temperature, frames.join(",")
    );
    let page = include_str!("../assets/viewer.html").replace("__DATA__", &json);
    let head = "<!doctype html>\n<html lang=\"fa\">\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n";
    std::fs::write(path, format!("{head}{page}"))?;
    Ok(())
}

/// Builds `viewer.html` and `movie.gif` from `movie.bin` in the output directory.
pub fn render(dir: &str) -> Res {
    let m = Movie::load(&format!("{dir}/movie.bin"))?;
    write_html(&m, &format!("{dir}/viewer.html"))?;
    println!("Interactive viewer: {dir}/viewer.html (open it in a web browser)");
    crate::film::render(&m, dir)
}
