//! Static properties of a single N atom in pure fcc Fe, Ni and Cr, used to calibrate and to
//! document the N–metal Morse parameters.

use crate::potential::{zbl, Potential};
use crate::rng::Rng;
use crate::structure;
use crate::system::System;
use crate::units::*;

#[derive(Debug)]
pub struct NProps {
    /// Energy released when a free N atom goes into an octahedral site (eV).
    pub binding_oct: f64,
    /// Mean distance to the six nearest metal atoms (Å).
    pub bond: f64,
    /// Energy of the tetrahedral site relative to the octahedral one (eV).
    pub tet_minus_oct: f64,
    /// Lowest octahedral-to-octahedral migration barrier (eV).
    pub barrier: f64,
    /// Energy gained when a vacancy sits next to the N atom (eV, positive = attractive).
    pub vacancy_binding: f64,
}

const A: f64 = 3.60;
const CELLS: usize = 4;

fn pure(metal: u8) -> System {
    let mut rng = Rng::new(1);
    let mut s = structure::fcc([CELLS; 3], A, &mut rng, true);
    s.kind.iter_mut().for_each(|k| *k = metal);
    s
}

/// Relaxed energy with N started at `at` (fractional unit-cell coordinates relative to the
/// origin of the lattice). If `normal` is given, N may only move perpendicular to it.
fn energy(pot: &Potential, metal: u8, at: Option<V3>, normal: Option<V3>, vacancy: Option<V3>) -> (f64, System) {
    let mut s = pure(metal);
    let origin = s.pos[0];
    let abs = |f: V3| -> V3 { std::array::from_fn(|k| origin[k] + (f[k] + 1.0) * A) };
    if let Some(v) = vacancy {
        let target = abs(v);
        let i = (0..s.len())
            .find(|&i| s.delta(&s.pos[i], &target).iter().map(|x| x * x).sum::<f64>() < 0.01)
            .expect("lattice site");
        s.remove(i);
    }
    let mut n_index = usize::MAX;
    if let Some(f) = at {
        s.add(N, abs(f), [0.0; 3]);
        n_index = s.len() - 1;
    }
    let e = s.relax(pot, 0.002, 1500, |force| {
        let (Some(n), true) = (normal, n_index != usize::MAX) else { return };
        // Hold the centre of mass of the host, otherwise the whole crystal slides so that the
        // constrained N atom ends up in an octahedral site again.
        let hosts = (force.len() - 1) as f64;
        let mut mean = [0.0; 3];
        for (i, f) in force.iter().enumerate() {
            if i != n_index {
                for k in 0..3 {
                    mean[k] += f[k] / hosts;
                }
            }
        }
        for (i, f) in force.iter_mut().enumerate() {
            if i != n_index {
                for k in 0..3 {
                    f[k] -= mean[k];
                }
            }
        }
        let norm2: f64 = n.iter().map(|x| x * x).sum();
        let p: f64 = (0..3).map(|k| force[n_index][k] * n[k]).sum::<f64>() / norm2;
        for k in 0..3 {
            force[n_index][k] -= p * n[k];
        }
    });
    (e, s)
}

pub fn n_properties(pot: &Potential, metal: u8) -> NProps {
    let oct = [0.5, 0.0, 0.0];
    let (e0, _) = energy(pot, metal, None, None, None);
    let (eo, s) = energy(pot, metal, Some(oct), None, None);
    let ni = s.len() - 1;
    let mut r: Vec<f64> = (0..ni)
        .map(|i| s.delta(&s.pos[i], &s.pos[ni]).iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();
    r.sort_by(f64::total_cmp);
    let tet = [0.25, 0.25, 0.25];
    let (et, _) = energy(pot, metal, Some(tet), Some([1.0, 1.0, 1.0]), None);
    // Highest constrained energy along a straight segment.
    let path = |a: V3, b: V3| -> f64 {
        let dir: V3 = std::array::from_fn(|k| b[k] - a[k]);
        (1..10)
            .map(|j| {
                let t = j as f64 / 10.0;
                let p: V3 = std::array::from_fn(|k| a[k] + t * dir[k]);
                energy(pot, metal, Some(p), Some(dir), None).0
            })
            .fold(eo, f64::max)
    };
    let next = [0.0, 0.5, 0.0];
    let direct = path(oct, next);
    let via_tet = path(oct, tet).max(path(tet, next));
    // Vacancy on a lattice site neighbouring the octahedral site.
    let site = [0.0, 0.0, 0.0];
    let (ev, _) = energy(pot, metal, None, None, Some(site));
    let (env, _) = energy(pot, metal, Some(oct), None, Some(site));
    NProps {
        binding_oct: e0 - eo,
        bond: r[..6].iter().sum::<f64>() / 6.0,
        tet_minus_oct: et - eo,
        barrier: direct.min(via_tet) - eo,
        vacancy_binding: (eo - e0) - (env - ev),
    }
}

/// Binding energy (eV, positive = attractive) between an octahedral N atom and a substitutional
/// `solute` atom on a first-neighbour site in fcc Fe. These values were not used as fitting
/// targets, so they are an independent test of the N–metal model.
pub fn solute_binding(pot: &Potential, solute: u8) -> f64 {
    let run = |with_n: bool, with_x: bool| -> f64 {
        let mut rng = Rng::new(1);
        let mut s = structure::fcc([CELLS; 3], A, &mut rng, true);
        s.kind.iter_mut().for_each(|k| *k = FE);
        let origin = s.pos[0];
        let abs = |f: V3| -> V3 { std::array::from_fn(|k| origin[k] + (f[k] + 1.0) * A) };
        if with_x {
            let target = abs([0.0; 3]);
            let i = (0..s.len())
                .find(|&i| s.delta(&s.pos[i], &target).iter().map(|x| x * x).sum::<f64>() < 0.01)
                .expect("lattice site");
            s.kind[i] = solute;
        }
        if with_n {
            s.add(N, abs([0.5, 0.0, 0.0]), [0.0; 3]);
        }
        s.relax(pot, 0.002, 1500, |_| {})
    };
    run(true, false) + run(false, true) - run(true, true) - run(false, false)
}

/// `md316l export`: writes a disordered alloy configuration (LAMMPS data file) together with
/// the energy and forces computed by this program, and N–Fe dimer energies, so that an
/// independent code can verify them (see `tools/lammps_crosscheck.py`). All metal–metal
/// distances stay above the short-range splice, where the potential is the published EAM.
pub fn export(pot: &Potential, dir: &str) -> std::io::Result<()> {
    use std::fmt::Write as _;
    std::fs::create_dir_all(dir)?;
    let mut rng = Rng::new(20);
    let mut s = structure::fcc([6, 6, 6], 3.6251, &mut rng, true);
    for p in &mut s.pos {
        for k in 0..3 {
            p[k] = (p[k] + (0.10 * rng.normal()).clamp(-0.18, 0.18)).rem_euclid(s.box_len[k]);
        }
    }
    s.invalidate();
    s.compute_forces(pot);
    let mut data = format!("md316l cross-check\n\n{} atoms\n3 atom types\n\n", s.len());
    for (k, axis) in ["x", "y", "z"].iter().enumerate() {
        let _ = writeln!(data, "0.0 {:.12} {axis}lo {axis}hi", s.box_len[k]);
    }
    data.push_str("\nMasses\n\n");
    for t in 0..3 {
        let _ = writeln!(data, "{} {}", t + 1, MASS[t]);
    }
    data.push_str("\nAtoms # atomic\n\n");
    let mut forces = format!("{:.12}\n", s.pot_energy);
    for i in 0..s.len() {
        let p = s.pos[i];
        let _ = writeln!(data, "{} {} {:.12} {:.12} {:.12}", i + 1, s.kind[i] + 1, p[0], p[1], p[2]);
        let f = s.force[i];
        let _ = writeln!(forces, "{} {:.12} {:.12} {:.12}", i + 1, f[0], f[1], f[2]);
    }
    std::fs::write(format!("{dir}/config.data"), data)?;
    std::fs::write(format!("{dir}/forces_md316l.txt"), forces)?;
    let mut dimer = String::from("r_A,V_N_Fe_eV\n");
    for r in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] {
        let _ = writeln!(dimer, "{r},{:.8}", pot.pair[N as usize * NSPECIES + FE as usize].eval(r).0);
    }
    std::fs::write(format!("{dir}/dimer_md316l.csv"), dimer)?;
    println!("Cross-check files written to {dir}/");
    Ok(())
}

/// `md316l check`: prints potential properties and numerical consistency tests.
pub fn check(pot: &Potential) -> bool {
    let mut ok = true;
    println!("1) N–metal interaction (single N in pure fcc metal, a = {A} Å)");
    println!("   metal  E_bind(oct) eV  d(N-M) Å  E_tet-E_oct eV  barrier eV  E_vac-bind eV");
    for m in [FE, CR, NI] {
        let p = n_properties(pot, m);
        println!(
            "   {:<5}  {:>14.3}  {:>8.3}  {:>14.3}  {:>10.3}  {:>13.3}",
            NAMES[m as usize], p.binding_oct, p.bond, p.tet_minus_oct, p.barrier, p.vacancy_binding
        );
    }

    println!("   fitting targets (not an independent test): octahedral site preferred, barrier about");
    println!("   1.4-1.9 eV and N-vacancy binding about 0.3-1.0 eV");
    println!("   independent test, N next to one substitutional solute in fcc Fe (positive = attractive):");
    println!(
        "   N-Cr {:+.3} eV (DFT +0.15 to +0.26)     N-Ni {:+.3} eV (DFT -0.13 to -0.06)",
        solute_binding(pot, CR),
        solute_binding(pot, NI)
    );
    println!("\n2) Short-range repulsion (pair part only), eV");
    for (a, b) in [(N, FE), (FE, FE)] {
        print!("   {}-{}:", NAMES[a as usize], NAMES[b as usize]);
        let mut prev = f64::INFINITY;
        for r in [0.3, 0.6, 1.0, 1.3, 1.6] {
            let v = pot.pair[a as usize * NSPECIES + b as usize].eval(r).0;
            ok &= v < prev;
            prev = v;
            print!("  V({r})={v:.1} [ZBL {:.1}]", zbl(r, ZNUM[a as usize], ZNUM[b as usize]).0);
        }
        println!();
    }

    // N in the alloy, 500 eV: 4 atoms per cubic cell of 3.62 Å.
    let se = crate::implant::stopping_cross_section(ZNUM[N as usize], MASS[N as usize], 500.0);
    let per_nm = se * 4.0 / 3.62f64.powi(3) * 10.0;
    println!("   electronic stopping of 500 eV N: {per_nm:.1} eV/nm (Lindhard-Scharff, expected about 35)");
    ok &= (25.0..45.0).contains(&per_nm);

    println!("\n3) Bulk Fe70 Cr18 Ni12");
    let a = structure::lattice_constant(pot, 300.0, 5);
    println!("   lattice constant at 300 K: {a:.4} Å (316L experiment ≈ 3.59 Å)");
    let mut rng = Rng::new(7);
    let mut s = structure::fcc([5, 5, 5], a, &mut rng, true);
    let ecoh = s.relax(pot, 0.01, 500, |_| {}) / s.len() as f64;
    println!("   relaxed cohesive energy:   {ecoh:.3} eV/atom");

    println!("\n4) Forces against numerical derivative of the energy");
    let mut s = structure::fcc([4, 4, 4], a, &mut rng, true);
    for p in &mut s.pos {
        for k in 0..3 {
            p[k] += 0.15 * rng.normal();
        }
    }
    s.add(N, [0.5 * a + 1.0, 1.3 * a, 1.7 * a], [0.0; 3]);
    s.add(N, [2.1 * a, 2.4 * a, 0.9 * a], [0.0; 3]);
    s.compute_forces(pot);
    let f = s.force.clone();
    let mut worst: f64 = 0.0;
    for i in [0, 7, 100, s.len() - 2, s.len() - 1] {
        for k in 0..3 {
            let h = 1e-5;
            let x = s.pos[i][k];
            s.pos[i][k] = x + h;
            s.compute_forces(pot);
            let ep = s.pot_energy;
            s.pos[i][k] = x - h;
            s.compute_forces(pot);
            let em = s.pot_energy;
            s.pos[i][k] = x;
            let num = -(ep - em) / (2.0 * h);
            worst = worst.max((num - f[i][k]).abs() / (1.0 + f[i][k].abs()));
        }
    }
    println!("   largest relative error: {worst:.2e}");
    ok &= worst < 1e-5;

    println!("\n5) Energy conservation, NVE");
    let mut s = structure::fcc([5, 5, 5], a, &mut rng, true);
    s.thermalize(600.0, &mut rng);
    s.compute_forces(pot);
    let e0 = s.pot_energy + s.kinetic_energy();
    for _ in 0..2000 {
        s.step(pot, 1.0);
    }
    let drift = (s.pot_energy + s.kinetic_energy() - e0) / s.len() as f64;
    println!("   thermal run, 2 ps at dt = 1 fs:   ΔE = {drift:.2e} eV/atom");
    ok &= drift.abs() < 1e-4;
    // A 300 eV N cascade with the adaptive time step.
    let n = s.add(N, [1.1 * a, 1.7 * a, 0.3 * a], [0.0; 3]);
    let v = speed(300.0, MASS[N as usize]);
    let idx = s.id.iter().position(|&i| i == n).expect("ion");
    s.vel[idx] = [0.31 * v, 0.17 * v, (1.0f64 - 0.31 * 0.31 - 0.17 * 0.17).sqrt() * v];
    s.compute_forces(pot);
    let e0 = s.pot_energy + s.kinetic_energy();
    let mut t = 0.0;
    while t < 500.0 {
        let dt = s.adaptive_dt(2.0, 0.05);
        s.step(pot, dt);
        t += dt;
    }
    let drift = s.pot_energy + s.kinetic_energy() - e0;
    println!("   300 eV cascade, 0.5 ps adaptive:  ΔE = {drift:.3} eV total ({:.3} % of ion energy)", drift.abs() / 3.0);
    ok &= drift.abs() < 3.0;

    println!("\nRESULT: {}", if ok { "all numerical checks passed" } else { "CHECK FAILED" });
    ok
}
