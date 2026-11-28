//! Atom storage, simulation cell, neighbour list and force evaluation.

use crate::potential::Potential;
use crate::rng::Rng;
use crate::units::*;

/// An interacting pair, kept between the density pass and the force pass.
#[derive(Clone, Copy)]
struct Bond {
    j: u32,
    /// Separation vector divided by the distance.
    unit: V3,
    r: f64,
    de: f64,
    drho_i: f64,
    drho_j: f64,
}

#[derive(Clone)]
pub struct System {
    pub pos: Vec<V3>,
    pub vel: Vec<V3>,
    pub force: Vec<V3>,
    pub kind: Vec<u8>,
    /// Stable identifier of each atom (survives removal of other atoms).
    pub id: Vec<usize>,
    /// Frozen atoms never move (bottom anchor layers).
    pub frozen: Vec<bool>,
    /// Periodic image counters in x and y, used to unwrap trajectories.
    pub image: Vec<[i32; 2]>,
    pub box_len: V3,
    pub periodic: [bool; 3],
    next_id: usize,
    // Neighbour list (half list, compressed rows).
    nb_start: Vec<usize>,
    nb: Vec<u32>,
    nb_ref: Vec<V3>,
    skin: f64,
    dirty: bool,
    // Work arrays.
    rho: Vec<f64>,
    dfdrho: Vec<f64>,
    cache: Vec<Bond>,
    cache_start: Vec<usize>,
    close: Vec<(u32, V3, f64)>,
    pub pot_energy: f64,
    /// Virial Σ r·f (eV), used for the pressure.
    pub virial: f64,
}

impl System {
    pub fn new(box_len: V3, periodic: [bool; 3]) -> Self {
        System {
            pos: vec![], vel: vec![], force: vec![], kind: vec![], id: vec![], frozen: vec![],
            image: vec![], box_len, periodic, next_id: 0,
            nb_start: vec![], nb: vec![], nb_ref: vec![], skin: 0.8, dirty: true,
            rho: vec![], dfdrho: vec![], cache: vec![], cache_start: vec![], close: vec![], pot_energy: 0.0, virial: 0.0,
        }
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn add(&mut self, kind: u8, pos: V3, vel: V3) -> usize {
        self.pos.push(pos);
        self.vel.push(vel);
        self.force.push([0.0; 3]);
        self.kind.push(kind);
        self.frozen.push(false);
        self.image.push([0, 0]);
        let id = self.next_id;
        self.id.push(id);
        self.next_id += 1;
        self.dirty = true;
        id
    }

    /// Removes the atom at index `i` (the last atom takes its place).
    pub fn remove(&mut self, i: usize) {
        self.pos.swap_remove(i);
        self.vel.swap_remove(i);
        self.force.swap_remove(i);
        self.kind.swap_remove(i);
        self.id.swap_remove(i);
        self.frozen.swap_remove(i);
        self.image.swap_remove(i);
        self.dirty = true;
    }

    pub fn invalidate(&mut self) {
        self.dirty = true;
    }

    /// Position with periodic wrapping removed.
    pub fn unwrapped(&self, i: usize) -> V3 {
        [
            self.pos[i][0] + self.image[i][0] as f64 * self.box_len[0],
            self.pos[i][1] + self.image[i][1] as f64 * self.box_len[1],
            self.pos[i][2],
        ]
    }

    /// Minimum-image separation a − b.
    #[inline(always)]
    pub fn delta(&self, a: &V3, b: &V3) -> V3 {
        let mut d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        for k in 0..3 {
            if self.periodic[k] {
                let l = self.box_len[k];
                d[k] -= l * (d[k] / l).round_ties_even();
            }
        }
        d
    }

    fn wrap(&mut self) {
        for i in 0..self.pos.len() {
            for k in 0..3 {
                if !self.periodic[k] {
                    continue;
                }
                let l = self.box_len[k];
                let s = (self.pos[i][k] / l).floor();
                if s != 0.0 {
                    self.pos[i][k] -= s * l;
                    if k < 2 {
                        self.image[i][k] += s as i32;
                    }
                }
            }
        }
    }

    fn needs_rebuild(&self) -> bool {
        if self.dirty || self.nb_ref.len() != self.len() {
            return true;
        }
        let lim = 0.25 * self.skin * self.skin;
        self.pos.iter().zip(&self.nb_ref).any(|(p, q)| {
            let d = self.delta(p, q);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > lim
        })
    }

    fn build_neighbors(&mut self, pot: &Potential) {
        self.wrap();
        let n = self.len();
        let rlist = pot.rc_metal + self.skin;
        // Cells half as wide as the list radius, searched two cells in each direction.
        // Open directions are binned over the extent of the atoms.
        let mut lo = [0.0; 3];
        let mut ext = self.box_len;
        for k in 0..3 {
            if !self.periodic[k] {
                let mn = self.pos.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
                let mx = self.pos.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
                lo[k] = mn;
                ext[k] = (mx - mn).max(rlist) + 1e-6;
            }
        }
        let dims: [usize; 3] =
            std::array::from_fn(|k| ((2.0 * ext[k] / rlist).floor() as usize).clamp(1, 96));
        let cell_of: Vec<usize> = self
            .pos
            .iter()
            .map(|p| {
                let c: [usize; 3] = std::array::from_fn(|k| {
                    (((p[k] - lo[k]) / ext[k] * dims[k] as f64) as usize).min(dims[k] - 1)
                });
                (c[2] * dims[1] + c[1]) * dims[0] + c[0]
            })
            .collect();
        // Counting sort of the atoms into contiguous cell blocks.
        let ncell = dims[0] * dims[1] * dims[2];
        let mut start = vec![0usize; ncell + 1];
        for &c in &cell_of {
            start[c + 1] += 1;
        }
        for c in 0..ncell {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut sorted: Vec<(V3, u32, u8)> = vec![([0.0; 3], 0, 0); n];
        for i in 0..n {
            let c = cell_of[i];
            sorted[fill[c]] = (self.pos[i], i as u32, self.kind[i]);
            fill[c] += 1;
        }
        // Distinct neighbouring cell coordinates along each axis.
        let axis: Vec<Vec<Vec<usize>>> = (0..3)
            .map(|k| {
                let m = dims[k] as isize;
                (0..m)
                    .map(|c| {
                        let mut v: Vec<usize> = (-2..=2)
                            .filter_map(|o| {
                                let x = c + o;
                                if self.periodic[k] {
                                    Some(x.rem_euclid(m) as usize)
                                } else {
                                    (x >= 0 && x < m).then_some(x as usize)
                                }
                            })
                            .collect();
                        v.sort_unstable();
                        v.dedup();
                        v
                    })
                    .collect()
            })
            .collect();
        let inv: V3 = std::array::from_fn(|k| 1.0 / self.box_len[k]);
        let len: V3 = std::array::from_fn(|k| if self.periodic[k] { self.box_len[k] } else { 0.0 });
        let cut2: [f64; NSPECIES * NSPECIES] =
            std::array::from_fn(|k| (pot.rc2[k].sqrt() + self.skin).powi(2));
        self.nb_start.clear();
        self.nb_start.push(0);
        let mut m = 0;
        for i in 0..n {
            let pi = self.pos[i];
            let ki = self.kind[i] as usize * NSPECIES;
            let c = cell_of[i];
            let (cx, cy, cz) = (c % dims[0], c / dims[0] % dims[1], c / (dims[0] * dims[1]));
            for &z in &axis[2][cz] {
                for &y in &axis[1][cy] {
                    for &x in &axis[0][cx] {
                        let cell = (z * dims[1] + y) * dims[0] + x;
                        let block = &sorted[start[cell]..start[cell + 1]];
                        if self.nb.len() < m + block.len() {
                            self.nb.resize((m + block.len()) * 2, 0);
                        }
                        for &(pj, j, kj) in block {
                            let d: V3 = std::array::from_fn(|k| {
                                let x = pi[k] - pj[k];
                                x - len[k] * (x * inv[k]).round_ties_even()
                            });
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            self.nb[m] = j;
                            m += ((j as usize > i) & (r2 < cut2[ki + kj as usize])) as usize;
                        }
                    }
                }
            }
            self.nb_start.push(m);
        }
        self.nb_ref.clone_from(&self.pos);
        self.dirty = false;
    }

    /// Computes forces, potential energy and virial.
    pub fn compute_forces(&mut self, pot: &Potential) {
        if self.needs_rebuild() {
            self.build_neighbors(pot);
        }
        let n = self.len();
        self.rho.clear();
        self.rho.resize(n, 0.0);
        self.dfdrho.clear();
        self.dfdrho.resize(n, 0.0);
        for f in &mut self.force {
            *f = [0.0; 3];
        }
        self.cache.clear();
        self.cache_start.clear();
        self.cache_start.push(0);
        let mut energy = 0.0;
        let mut virial = 0.0;
        let inv = [1.0 / self.box_len[0], 1.0 / self.box_len[1], 1.0 / self.box_len[2]];
        let len: V3 = std::array::from_fn(|k| if self.periodic[k] { self.box_len[k] } else { 0.0 });
        // Pass 1: pair terms and electron densities.
        for i in 0..n {
            let pi = self.pos[i];
            let ti = self.kind[i] as usize;
            let row = &self.nb[self.nb_start[i]..self.nb_start[i + 1]];
            // Branch-free selection of the neighbours inside the cutoff.
            if self.close.len() < row.len() {
                self.close.resize(row.len(), (0, [0.0; 3], 0.0));
            }
            let mut m = 0;
            for &j in row {
                let pj = &self.pos[j as usize];
                let d: V3 = std::array::from_fn(|k| {
                    let x = pi[k] - pj[k];
                    x - len[k] * (x * inv[k]).round_ties_even()
                });
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                self.close[m] = (j, d, r2);
                m += (r2 < pot.rc2[ti * NSPECIES + self.kind[j as usize] as usize]) as usize;
            }
            let mut rho_i = 0.0;
            for &(j, d, r2) in &self.close[..m] {
                let ju = j as usize;
                let tj = self.kind[ju] as usize;
                let r = r2.sqrt();
                let pair = &pot.pair[ti * NSPECIES + tj];
                let loc = pair.locate(r);
                let (e, de) = pair.at(loc);
                energy += e;
                let (mut drho_i, mut drho_j) = (0.0, 0.0);
                if ti < 3 && tj < 3 {
                    // Density felt by i comes from species j, and vice versa.
                    let (rj, drj) = pot.dens[tj].at(loc);
                    rho_i += rj;
                    drho_i = drj;
                    if ti == tj {
                        self.rho[ju] += rj;
                        drho_j = drj;
                    } else {
                        let (ri, dri) = pot.dens[ti].at(loc);
                        self.rho[ju] += ri;
                        drho_j = dri;
                    }
                }
                let ir = 1.0 / r;
                self.cache.push(Bond { j, unit: [d[0] * ir, d[1] * ir, d[2] * ir], r, de, drho_i, drho_j });
            }
            self.rho[i] += rho_i;
            self.cache_start.push(self.cache.len());
        }
        for i in 0..n {
            let t = self.kind[i] as usize;
            if t < 3 {
                let (f, df) = pot.embed[t].eval(self.rho[i]);
                energy += f;
                self.dfdrho[i] = df;
            }
        }
        // Pass 2: forces.
        for i in 0..n {
            let mut fi = [0.0; 3];
            let dfi = self.dfdrho[i];
            for b in &self.cache[self.cache_start[i]..self.cache_start[i + 1]] {
                let j = b.j as usize;
                let dedr = b.de + dfi * b.drho_i + self.dfdrho[j] * b.drho_j;
                for k in 0..3 {
                    let f = -dedr * b.unit[k];
                    fi[k] += f;
                    self.force[j][k] -= f;
                }
                virial -= dedr * b.r;
            }
            for k in 0..3 {
                self.force[i][k] += fi[k];
            }
        }
        self.pot_energy = energy;
        self.virial = virial;
    }

    pub fn kinetic_energy(&self) -> f64 {
        (0..self.len())
            .filter(|&i| !self.frozen[i])
            .map(|i| kinetic(&self.vel[i], MASS[self.kind[i] as usize]))
            .sum()
    }

    pub fn temperature_of(&self, select: impl Fn(usize) -> bool) -> f64 {
        let (mut e, mut n) = (0.0, 0usize);
        for i in 0..self.len() {
            if !self.frozen[i] && select(i) {
                e += kinetic(&self.vel[i], MASS[self.kind[i] as usize]);
                n += 1;
            }
        }
        if n == 0 { 0.0 } else { 2.0 * e / (3.0 * n as f64 * KB) }
    }

    pub fn thermalize(&mut self, t: f64, rng: &mut Rng) {
        for i in 0..self.len() {
            let s = (KB * t * ACC / MASS[self.kind[i] as usize]).sqrt();
            self.vel[i] = if self.frozen[i] {
                [0.0; 3]
            } else {
                [s * rng.normal(), s * rng.normal(), s * rng.normal()]
            };
        }
    }

    /// Berendsen velocity rescaling of the selected atoms.
    pub fn berendsen(&mut self, t0: f64, tau: f64, dt: f64, select: impl Fn(&System, usize) -> bool) {
        let t = self.temperature_of(|i| select(self, i));
        if t <= 1e-9 {
            return;
        }
        let lambda = (1.0 + dt / tau * (t0 / t - 1.0)).max(0.25).min(4.0).sqrt();
        for i in 0..self.len() {
            if !self.frozen[i] && select(self, i) {
                for k in 0..3 {
                    self.vel[i][k] *= lambda;
                }
            }
        }
    }

    /// Largest time step (fs) such that no atom moves more than `dx_max` Å.
    pub fn adaptive_dt(&self, dt_max: f64, dx_max: f64) -> f64 {
        let v2 = self
            .vel
            .iter()
            .map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            .fold(0.0, f64::max);
        if v2 > 0.0 { dt_max.min(dx_max / v2.sqrt()) } else { dt_max }
    }

    /// One velocity-Verlet step. Forces must be current on entry and are current on exit.
    pub fn step(&mut self, pot: &Potential, dt: f64) {
        for i in 0..self.len() {
            if self.frozen[i] {
                continue;
            }
            let a = 0.5 * dt * ACC / MASS[self.kind[i] as usize];
            for k in 0..3 {
                self.vel[i][k] += a * self.force[i][k];
                self.pos[i][k] += dt * self.vel[i][k];
            }
        }
        self.compute_forces(pot);
        for i in 0..self.len() {
            if self.frozen[i] {
                continue;
            }
            let a = 0.5 * dt * ACC / MASS[self.kind[i] as usize];
            for k in 0..3 {
                self.vel[i][k] += a * self.force[i][k];
            }
        }
    }

    /// FIRE energy minimisation. `constraint` may modify the forces before they are applied.
    pub fn relax(&mut self, pot: &Potential, ftol: f64, max_steps: usize, constraint: impl Fn(&mut [V3])) -> f64 {
        let n = self.len();
        let mut v = vec![[0.0f64; 3]; n];
        let (mut dt, mut alpha, mut positive) = (0.5, 0.1, 0);
        for _ in 0..max_steps {
            self.compute_forces(pot);
            let mut f = self.force.clone();
            constraint(&mut f);
            for i in 0..n {
                if self.frozen[i] {
                    f[i] = [0.0; 3];
                }
            }
            let fmax = f.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
            if fmax < ftol {
                break;
            }
            let dot = |a: &[V3], b: &[V3]| -> f64 {
                a.iter().zip(b).map(|(x, y)| x[0] * y[0] + x[1] * y[1] + x[2] * y[2]).sum()
            };
            let p = dot(&f, &v);
            let (vn, fn_) = (dot(&v, &v).sqrt(), dot(&f, &f).sqrt());
            if p > 0.0 {
                for i in 0..n {
                    for k in 0..3 {
                        v[i][k] = (1.0 - alpha) * v[i][k] + alpha * f[i][k] / fn_ * vn;
                    }
                }
                positive += 1;
                if positive > 5 {
                    dt = f64::min(dt * 1.1, 2.0);
                    alpha *= 0.99;
                }
            } else {
                v.iter_mut().for_each(|x| *x = [0.0; 3]);
                dt *= 0.5;
                alpha = 0.1;
                positive = 0;
            }
            for i in 0..n {
                let a = dt * ACC / MASS[self.kind[i] as usize].max(20.0);
                let mut dx = [0.0; 3];
                for k in 0..3 {
                    v[i][k] += a * f[i][k];
                    dx[k] = (dt * v[i][k]).clamp(-0.1, 0.1);
                    self.pos[i][k] += dx[k];
                }
            }
        }
        self.compute_forces(pot);
        self.pot_energy
    }
}
