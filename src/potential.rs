//! Interatomic potentials.
//!
//! * Metal–metal (Fe, Ni, Cr): EAM of Zhou, Foster & Sills, J. Comput. Chem. 39, 2420 (2018),
//!   read from a LAMMPS `eam/alloy` file. For collision cascades the pair term is blended into the
//!   universal ZBL repulsion at short range and the electron density is saturated there.
//! * N–metal: ZBL at short range blended into a Morse well (calibrated in this project, see
//!   `calibrate.rs` and the README).
//! * N–N: purely repulsive ZBL (N₂ formation is not modelled).

use crate::units::*;

/// Blend window (Å) between ZBL and EAM for metal–metal pairs.
const MM_R1: f64 = 1.0;
const MM_R2: f64 = 1.9;
/// Blend window (Å) between ZBL and Morse for N–metal pairs.
const NM_R1: f64 = 0.7;
const NM_R2: f64 = 1.4;
/// The Morse tail is switched off smoothly between these radii (Å).
pub const NM_RS: f64 = 2.5;
pub const NM_RC: f64 = 3.2;
/// N–N cutoff (Å).
const NN_RS: f64 = 2.2;
const NN_RC: f64 = 2.8;

/// Morse parameters of one N–metal pair: depth D (eV), stiffness α (1/Å), minimum r₀ (Å).
#[derive(Clone, Copy, Debug)]
pub struct Morse {
    pub d: f64,
    pub alpha: f64,
    pub r0: f64,
}

/// Calibrated values (order Fe, Ni, Cr).
pub const DEFAULT_MORSE: [Morse; 3] = [
    Morse { d: 0.90, alpha: 2.30, r0: 1.95 }, // Fe–N
    Morse { d: 0.78, alpha: 2.90, r0: 1.95 }, // Ni–N
    Morse { d: 1.05, alpha: 2.60, r0: 1.95 }, // Cr–N
];

/// Calibrated values with all well depths multiplied by `scale`.
pub fn scaled_morse(scale: f64) -> [Morse; 3] {
    DEFAULT_MORSE.map(|m| Morse { d: m.d * scale, ..m })
}

/// Universal Ziegler–Biersack–Littmark screened Coulomb potential: (V, dV/dr).
pub fn zbl(r: f64, z1: f64, z2: f64) -> (f64, f64) {
    const C: [f64; 4] = [0.18175, 0.50986, 0.28022, 0.02817];
    const D: [f64; 4] = [3.19980, 0.94229, 0.40290, 0.20162];
    let a = 0.46850 / (z1.powf(0.23) + z2.powf(0.23));
    let x = r / a;
    let (mut phi, mut dphi) = (0.0, 0.0);
    for k in 0..4 {
        let e = C[k] * (-D[k] * x).exp();
        phi += e;
        dphi -= D[k] * e / a;
    }
    let k = KE2 * z1 * z2;
    (k * phi / r, k * (dphi / r - phi / (r * r)))
}

/// Quintic smooth step from 0 (r ≤ a) to 1 (r ≥ b): (s, ds/dr).
fn smooth(r: f64, a: f64, b: f64) -> (f64, f64) {
    if r <= a {
        (0.0, 0.0)
    } else if r >= b {
        (1.0, 0.0)
    } else {
        let t = (r - a) / (b - a);
        let s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
        let ds = 30.0 * t * t * (t - 1.0) * (t - 1.0) / (b - a);
        (s, ds)
    }
}

/// Function tabulated on a uniform grid with cubic-Hermite interpolation. The derivative
/// returned is the exact derivative of the interpolant, so forces are consistent with energies.
#[derive(Clone)]
pub struct Spline {
    x0: f64,
    inv_h: f64,
    c: Vec<[f64; 4]>,
}

impl Spline {
    fn build(x0: f64, x1: f64, n: usize, f: impl Fn(f64) -> f64) -> Self {
        let h = (x1 - x0) / n as f64;
        let y: Vec<f64> = (0..=n + 2).map(|i| f(x0 + (i as f64 - 1.0) * h)).collect();
        // Slopes (times h) by fourth-order differences of the source function.
        let slope = |x: f64| {
            let e = h * 0.25;
            (-f(x + 2.0 * e) + 8.0 * f(x + e) - 8.0 * f(x - e) + f(x - 2.0 * e)) / (12.0 * e) * h
        };
        let m: Vec<f64> = (0..=n).map(|i| slope(x0 + i as f64 * h)).collect();
        let c = (0..n)
            .map(|i| {
                let (p0, p1, m0, m1) = (y[i + 1], y[i + 2], m[i], m[i + 1]);
                [
                    p0,
                    m0,
                    -3.0 * p0 + 3.0 * p1 - 2.0 * m0 - m1,
                    2.0 * p0 - 2.0 * p1 + m0 + m1,
                ]
            })
            .collect();
        Spline { x0, inv_h: 1.0 / h, c }
    }

    /// Segment index and local coordinate of `x`. All pair and density tables share one grid,
    /// so this is done once per atom pair.
    #[inline(always)]
    pub fn locate(&self, x: f64) -> (usize, f64) {
        let u = ((x - self.x0) * self.inv_h).max(0.0);
        let i = (u as usize).min(self.c.len() - 1);
        (i, u - i as f64)
    }

    /// (value, derivative) at a location returned by `locate`.
    #[inline(always)]
    pub fn at(&self, (i, t): (usize, f64)) -> (f64, f64) {
        let c = &self.c[i];
        (
            c[0] + t * (c[1] + t * (c[2] + t * c[3])),
            (c[1] + t * (2.0 * c[2] + t * 3.0 * c[3])) * self.inv_h,
        )
    }

    /// (value, derivative). Outside the table the function is extended linearly.
    #[inline(always)]
    pub fn eval(&self, x: f64) -> (f64, f64) {
        let u = (x - self.x0) * self.inv_h;
        let last = self.c.len() - 1;
        let i = (u.max(0.0) as usize).min(last);
        let t = u - i as f64;
        let c = &self.c[i];
        let tc = t.clamp(0.0, 1.0);
        let d = c[1] + tc * (2.0 * c[2] + tc * 3.0 * c[3]);
        let v = c[0] + tc * (c[1] + tc * (c[2] + tc * c[3]));
        (v + d * (t - tc), d * self.inv_h)
    }
}

/// Catmull–Rom interpolation of the raw file data (uniform grid starting at 0).
fn cubic_data(y: &[f64], h: f64, x: f64) -> f64 {
    let n = y.len();
    let u = (x / h).max(0.0);
    if u >= (n - 1) as f64 {
        return y[n - 1];
    }
    let i = u as usize;
    let t = u - i as f64;
    let at = |k: isize| y[(i as isize + k).clamp(0, n as isize - 1) as usize];
    let (a, b, c, d) = (at(-1), at(0), at(1), at(2));
    b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
}

pub struct Potential {
    /// Pair terms for every species combination, index `a * NSPECIES + b`.
    pub pair: Vec<Spline>,
    /// Electron density emitted by each metal species.
    pub dens: Vec<Spline>,
    /// Embedding energy of each metal species.
    pub embed: Vec<Spline>,
    /// Squared cutoff for every species combination.
    pub rc2: [f64; NSPECIES * NSPECIES],
    pub rc_metal: f64,
}

impl Potential {
    pub fn load(path: &str, morse: &[Morse; 3]) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        let mut lines = text.lines().skip(3);
        let header: Vec<&str> = lines.next().ok_or("short file")?.split_whitespace().collect();
        let nel: usize = header[0].parse().map_err(|_| "bad element count")?;
        let elements: Vec<&str> = header[1..].to_vec();
        if elements.len() != nel || nel < 3 || elements[..3] != ["Fe", "Ni", "Cr"] {
            return Err(format!("expected elements Fe Ni Cr first, found {elements:?}"));
        }
        let mut tok = lines.flat_map(str::split_whitespace);
        let mut word = || tok.next().ok_or_else(|| "unexpected end of potential file".to_string());
        macro_rules! num {
            () => {
                word()?.parse::<f64>().map_err(|e| e.to_string())?
            };
        }
        let nrho = num!() as usize;
        let drho = num!();
        let nr = num!() as usize;
        let dr = num!();
        let rc = num!();
        let mut f_raw = Vec::new();
        let mut rho_raw = Vec::new();
        for _ in 0..nel {
            let _z = word()?;
            let _m = word()?;
            let _a = word()?;
            let _lat = word()?;
            let mut f = Vec::with_capacity(nrho);
            for _ in 0..nrho {
                f.push(num!());
            }
            let mut r = Vec::with_capacity(nr);
            for _ in 0..nr {
                r.push(num!());
            }
            f_raw.push(f);
            rho_raw.push(r);
        }
        // Pair tables hold r·φ(r), ordered (0,0), (1,0), (1,1), (2,0), ...
        let mut rphi = Vec::new();
        for i in 0..nel {
            for _j in 0..=i {
                let mut v = Vec::with_capacity(nr);
                for _ in 0..nr {
                    v.push(num!());
                }
                rphi.push(v);
            }
        }

        const NTAB: usize = 2500;
        const RMIN: f64 = 0.1;
        let rmax = rc.max(NM_RC);
        let mut pair = Vec::with_capacity(NSPECIES * NSPECIES);
        let mut rc2 = [0.0; NSPECIES * NSPECIES];
        for a in 0..NSPECIES {
            for b in 0..NSPECIES {
                let (za, zb) = (ZNUM[a], ZNUM[b]);
                let nn = a == N as usize && b == N as usize;
                let nm = !nn && (a == N as usize || b == N as usize);
                let spline = if nn {
                    rc2[a * NSPECIES + b] = NN_RC * NN_RC;
                    Spline::build(RMIN, rmax, NTAB, |r| {
                        let r = r.max(RMIN * 0.5);
                        zbl(r, za, zb).0 * (1.0 - smooth(r, NN_RS, NN_RC).0)
                    })
                } else if nm {
                    rc2[a * NSPECIES + b] = NM_RC * NM_RC;
                    let m = morse[if a == N as usize { b } else { a }];
                    Spline::build(RMIN, rmax, NTAB, |r| {
                        let r = r.max(RMIN * 0.5);
                        let e = (-m.alpha * (r - m.r0)).exp();
                        let well = m.d * (e * e - 2.0 * e) * (1.0 - smooth(r, NM_RS, NM_RC).0);
                        let s = smooth(r, NM_R1, NM_R2).0;
                        (1.0 - s) * zbl(r, za, zb).0 + s * well
                    })
                } else {
                    rc2[a * NSPECIES + b] = rc * rc;
                    let (hi, lo) = (a.max(b), a.min(b));
                    let tab = &rphi[hi * (hi + 1) / 2 + lo];
                    Spline::build(RMIN, rmax, NTAB, |r| {
                        let r = r.max(RMIN * 0.5);
                        let s = smooth(r, MM_R1, MM_R2).0;
                        let eam = if r >= rc { 0.0 } else { cubic_data(tab, dr, r) / r };
                        let z = if s < 1.0 { zbl(r, za, zb).0 } else { 0.0 };
                        (1.0 - s) * z + s * eam
                    })
                };
                pair.push(spline);
            }
        }
        let dens = (0..3)
            .map(|s| {
                let tab = &rho_raw[s];
                Spline::build(RMIN, rmax, NTAB, |r| {
                    // Saturate the density at short range (smooth, C¹ continuous).
                    let re = if r >= MM_R2 { r } else { MM_R2 - 0.2 * (1.0 - (-(MM_R2 - r) / 0.2).exp()) };
                    if re >= rc { 0.0 } else { cubic_data(tab, dr, re) }
                })
            })
            .collect();
        let rho_max = drho * (nrho - 1) as f64;
        let embed = (0..3)
            .map(|s| {
                let tab = &f_raw[s];
                Spline::build(0.0, rho_max, nrho * 2, |x| {
                    if x < 0.0 {
                        tab[0] + (tab[1] - tab[0]) / drho * x
                    } else {
                        cubic_data(tab, drho, x)
                    }
                })
            })
            .collect();
        Ok(Potential { pair, dens, embed, rc2, rc_metal: rc })
    }
}
