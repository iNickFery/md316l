//! Classification of the nitrogen atoms and defect (Wigner–Seitz) analysis.

use crate::system::System;
use crate::units::*;
use std::collections::VecDeque;

/// Depth below the outermost plane beyond which a N atom counts as implanted (Å).
pub const IMPLANT_DEPTH: f64 = 0.9;
/// Number of samples in each averaging window of the trapping criterion.
pub const WINDOW: usize = 5;
/// A N atom is trapped if its window-averaged position moved less than this (Å).
pub const TRAP_DISP: f64 = 0.7;
/// A trapped N closer than this to a vacant lattice site is vacancy-trapped (Å).
pub const VAC_RADIUS: f64 = 1.9;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    InFlight,
    Adsorbed,
    Diffusing,
    TrappedLattice,
    TrappedVacancy,
    /// Left through the top surface during its own collision window.
    Reflected,
    /// Left through the top surface later (re-emission caused by following ions or heating).
    Desorbed,
    /// Left through the bottom of the slab.
    Transmitted,
}

pub const NSTATE: usize = 8;

impl State {
    pub fn gone(self) -> bool {
        matches!(self, State::Reflected | State::Desorbed | State::Transmitted)
    }
    pub fn implanted(self) -> bool {
        matches!(self, State::Diffusing | State::TrappedLattice | State::TrappedVacancy)
    }
}

/// History of one implanted ion.
pub struct IonTrack {
    pub atom_id: usize,
    pub launched_fs: f64,
    pub state: State,
    pub history: VecDeque<V3>,
    pub entered: bool,
    /// Reference position for the displacement since the end of the ballistic phase.
    pub anchor: Option<V3>,
    pub depth: f64,
    /// Depth at the end of its own collision window (primary range).
    pub range_depth: Option<f64>,
}

impl IonTrack {
    pub fn new(atom_id: usize, launched_fs: f64) -> Self {
        IonTrack {
            atom_id, launched_fs, state: State::InFlight, history: VecDeque::with_capacity(2 * WINDOW),
            entered: false, anchor: None, depth: -10.0, range_depth: None,
        }
    }

    /// Updates the state of a N atom that is still in the simulation.
    pub fn update(&mut self, sys: &System, i: usize, now_fs: f64, z_surf: f64, vacancies: &[V3]) {
        let p = sys.unwrapped(i);
        if self.history.len() == 2 * WINDOW {
            self.history.pop_front();
        }
        self.history.push_back(p);
        self.depth = z_surf - p[2];
        if self.depth > IMPLANT_DEPTH {
            self.entered = true;
        }
        let age = now_fs - self.launched_fs;
        if self.anchor.is_none() && age >= 500.0 && self.depth > IMPLANT_DEPTH {
            self.anchor = Some(p);
        }
        self.state = if self.depth <= IMPLANT_DEPTH {
            if !self.entered && self.depth < -1.5 && sys.vel[i][2] < 0.0 {
                State::InFlight
            } else {
                State::Adsorbed
            }
        } else if self.history.len() < 2 * WINDOW {
            State::Diffusing
        } else {
            let mean = |from: usize| -> V3 {
                let mut m = [0.0; 3];
                for q in self.history.iter().skip(from).take(WINDOW) {
                    for k in 0..3 {
                        m[k] += q[k] / WINDOW as f64;
                    }
                }
                m
            };
            let (a, b) = (mean(0), mean(WINDOW));
            let d2: f64 = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum();
            if d2 > TRAP_DISP * TRAP_DISP {
                State::Diffusing
            } else {
                let near_vacancy = vacancies.iter().any(|v| {
                    let d = sys.delta(&sys.pos[i], v);
                    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < VAC_RADIUS * VAC_RADIUS
                });
                if near_vacancy { State::TrappedVacancy } else { State::TrappedLattice }
            }
        };
    }
}

/// Wigner–Seitz defect analysis against the thermally averaged reference lattice.
pub struct Lattice {
    sites: Vec<V3>,
    dims: [usize; 3],
    lo_z: f64,
    cells: Vec<Vec<u32>>,
    box_len: V3,
}

pub struct Defects {
    /// Positions of vacant sites in the analysed region.
    pub vacancies: Vec<V3>,
    pub interstitials: usize,
}

const CELL: f64 = 3.0;

impl Lattice {
    pub fn new(sites: Vec<V3>, box_len: V3) -> Self {
        let lo_z = sites.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min) - 0.1;
        let hi_z = sites.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max) + 0.1;
        let dims = [
            ((box_len[0] / CELL) as usize).max(1),
            ((box_len[1] / CELL) as usize).max(1),
            (((hi_z - lo_z) / CELL).ceil() as usize).max(1),
        ];
        let mut l = Lattice { sites, dims, lo_z, cells: vec![Vec::new(); dims[0] * dims[1] * dims[2]], box_len };
        for i in 0..l.sites.len() {
            let c = l.cell(&l.sites[i]);
            let idx = (c[2] as usize * l.dims[1] + c[1] as usize) * l.dims[0] + c[0] as usize;
            l.cells[idx].push(i as u32);
        }
        l
    }

    fn cell(&self, p: &V3) -> [isize; 3] {
        let f = |k: usize| {
            let x = p[k].rem_euclid(self.box_len[k]);
            ((x / self.box_len[k] * self.dims[k] as f64) as isize).min(self.dims[k] as isize - 1)
        };
        let z = (((p[2] - self.lo_z) / CELL).floor() as isize).min(self.dims[2] as isize - 1);
        [f(0), f(1), z]
    }

    /// Counts defects between `z_lo` and `z_hi`.
    pub fn analyse(&self, sys: &System, z_lo: f64, z_hi: f64) -> Defects {
        let mut occ = vec![0u32; self.sites.len()];
        for i in 0..sys.len() {
            if sys.kind[i] == N {
                continue;
            }
            let p = sys.pos[i];
            let c = self.cell(&p);
            let mut best = (6.25f64, usize::MAX); // atoms farther than 2.5 Å are in vacuum
            for dz in -1..=1 {
                let z = c[2] + dz;
                if z < 0 || z >= self.dims[2] as isize {
                    continue;
                }
                for dy in -1..=1 {
                    let y = (c[1] + dy).rem_euclid(self.dims[1] as isize);
                    for dx in -1..=1 {
                        let x = (c[0] + dx).rem_euclid(self.dims[0] as isize);
                        let idx = ((z * self.dims[1] as isize + y) * self.dims[0] as isize + x) as usize;
                        for &s in &self.cells[idx] {
                            let d = sys.delta(&p, &self.sites[s as usize]);
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if r2 < best.0 {
                                best = (r2, s as usize);
                            }
                        }
                    }
                }
            }
            if best.1 != usize::MAX {
                occ[best.1] += 1;
            }
        }
        let mut out = Defects { vacancies: Vec::new(), interstitials: 0 };
        for (s, &o) in occ.iter().enumerate() {
            let z = self.sites[s][2];
            if z < z_lo || z > z_hi {
                continue;
            }
            if o == 0 {
                out.vacancies.push(self.sites[s]);
            } else {
                out.interstitials += (o - 1) as usize;
            }
        }
        out
    }
}
