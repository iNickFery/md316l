//! Construction of the random fcc Fe–Cr–Ni solid solution (austenite) and its equilibration.

use crate::potential::Potential;
use crate::rng::Rng;
use crate::system::System;
use crate::units::*;

/// Atomic fractions of the simplified three-element 316L model.
pub const FRAC_CR: f64 = 0.18;
pub const FRAC_NI: f64 = 0.12;

const FCC: [[f64; 3]; 4] = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]];

/// Random species list with exact 70/18/12 (Fe/Cr/Ni) stoichiometry.
fn composition(n: usize, rng: &mut Rng) -> Vec<u8> {
    let ncr = (FRAC_CR * n as f64).round() as usize;
    let nni = (FRAC_NI * n as f64).round() as usize;
    let mut v = vec![CR; ncr];
    v.extend(std::iter::repeat(NI).take(nni));
    v.extend(std::iter::repeat(FE).take(n - ncr - nni));
    rng.shuffle(&mut v);
    v
}

/// fcc block of `cells` unit cells with lattice constant `a`. `z0` shifts the first plane.
pub fn fcc(cells: [usize; 3], a: f64, rng: &mut Rng, periodic_z: bool) -> System {
    let n = 4 * cells[0] * cells[1] * cells[2];
    let species = composition(n, rng);
    let box_len = [cells[0] as f64 * a, cells[1] as f64 * a, cells[2] as f64 * a];
    let mut s = System::new(box_len, [true, true, periodic_z]);
    let mut k = 0;
    for iz in 0..cells[2] {
        for iy in 0..cells[1] {
            for ix in 0..cells[0] {
                for b in FCC {
                    let p = [
                        (ix as f64 + b[0] + 0.25) * a,
                        (iy as f64 + b[1] + 0.25) * a,
                        (iz as f64 + b[2]) * a,
                    ];
                    s.add(species[k], p, [0.0; 3]);
                    k += 1;
                }
            }
        }
    }
    s
}

/// Zero-pressure lattice constant at temperature `t` from a short bulk simulation.
pub fn lattice_constant(pot: &Potential, t: f64, seed: u64) -> f64 {
    let mut rng = Rng::new(seed);
    let n = 6;
    let mut s = fcc([n, n, n], 3.60, &mut rng, true);
    s.thermalize(2.0 * t, &mut rng);
    s.compute_forces(pot);
    let dt = 2.0;
    let (mut sum, mut count) = (0.0, 0);
    for step in 0..2000 {
        s.step(pot, dt);
        s.berendsen(t, 100.0, dt, |_, _| true);
        let v = s.box_len[0] * s.box_len[1] * s.box_len[2];
        let kin = s.kinetic_energy();
        let pressure = (2.0 * kin + s.virial) / (3.0 * v) * EVA3_TO_GPA; // GPa
        // Berendsen barostat (compressibility ≈ 1/160 GPa⁻¹, τ = 200 fs).
        let mu = (1.0 + dt / 200.0 / 160.0 * pressure / 3.0).clamp(0.999, 1.001);
        for k in 0..3 {
            s.box_len[k] *= mu;
        }
        for p in &mut s.pos {
            for k in 0..3 {
                p[k] *= mu;
            }
        }
        if step >= 1200 {
            sum += s.box_len[0] / n as f64;
            count += 1;
        }
    }
    sum / count as f64
}

pub struct Slab {
    pub sys: System,
    /// Thermally averaged metal sites, the reference for defect analysis.
    pub sites: Vec<V3>,
    /// Height of the outermost atomic plane.
    pub z_surf: f64,
    /// Atoms below this height belong to the heat bath.
    pub z_bath: f64,
}

/// Builds a (001) slab with a free top surface and frozen bottom planes and equilibrates it.
pub fn slab(pot: &Potential, cells: [usize; 3], a: f64, t: f64, equil_fs: f64, rng: &mut Rng) -> Slab {
    let mut s = fcc(cells, a, rng, false);
    for i in 0..s.len() {
        s.frozen[i] = s.pos[i][2] < 0.75 * a; // two (002) planes
    }
    // Relax the surface, then thermalise.
    s.relax(pot, 0.05, 200, |_| {});
    s.thermalize(2.0 * t, rng);
    s.compute_forces(pot);
    let dt = 2.0;
    let steps = (equil_fs / dt) as usize;
    let start = steps * 3 / 4;
    let mut acc = vec![[0.0; 3]; s.len()];
    let first = s.pos.clone();
    for step in 0..steps {
        s.step(pot, dt);
        s.berendsen(t, 100.0, dt, |_, _| true);
        if step >= start {
            for i in 0..s.len() {
                let d = s.delta(&s.pos[i], &first[i]);
                for k in 0..3 {
                    acc[i][k] += d[k];
                }
            }
        }
    }
    let m = (steps - start).max(1) as f64;
    let sites: Vec<V3> = (0..s.len())
        .map(|i| std::array::from_fn(|k| first[i][k] + acc[i][k] / m))
        .collect();
    let top = sites.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
    let plane: Vec<f64> = sites.iter().map(|p| p[2]).filter(|z| *z > top - 0.6).collect();
    let z_surf = plane.iter().sum::<f64>() / plane.len() as f64;
    Slab { sys: s, sites, z_surf, z_bath: 2.25 * a }
}
