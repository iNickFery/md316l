//! Unit system: energy eV, length Å, time fs, mass amu.

/// Converts force/mass (eV/Å/amu) into acceleration (Å/fs²).
pub const ACC: f64 = 9.648_533_21e-3;
/// Boltzmann constant, eV/K.
pub const KB: f64 = 8.617_333_262e-5;
/// 1 eV/Å³ in GPa.
pub const EVA3_TO_GPA: f64 = 160.217_663;
/// Coulomb constant e²/(4πε₀), eV·Å.
pub const KE2: f64 = 14.399_645;

pub const NSPECIES: usize = 4;
pub const FE: u8 = 0;
pub const NI: u8 = 1;
pub const CR: u8 = 2;
pub const N: u8 = 3;

pub const NAMES: [&str; NSPECIES] = ["Fe", "Ni", "Cr", "N"];
pub const MASS: [f64; NSPECIES] = [55.845, 58.693, 51.996, 14.007];
pub const ZNUM: [f64; NSPECIES] = [26.0, 28.0, 24.0, 7.0];

pub type V3 = [f64; 3];

/// Speed (Å/fs) of a particle with kinetic energy `e` (eV) and mass `m` (amu).
pub fn speed(e: f64, m: f64) -> f64 {
    (2.0 * e * ACC / m).sqrt()
}

/// Kinetic energy (eV).
pub fn kinetic(v: &V3, m: f64) -> f64 {
    0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / ACC
}
