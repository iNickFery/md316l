//! Sequential ion bombardment of one target (replica) and the following annealing runs.

use crate::analysis::*;
use crate::config::Config;
use crate::movie::Recorder;
use crate::potential::{Potential, NM_RC};
use crate::rng::Rng;
use crate::structure::{self, Slab};
use crate::system::System;
use crate::units::*;
use std::collections::HashMap;
use std::io::Write;

/// Kinetic energy above which electronic stopping acts (eV).
const ELEC_MIN: f64 = 10.0;
/// Height above the surface from which ions are launched (Å).
pub const LAUNCH_HEIGHT: f64 = 4.0;

/// State of the whole replica at one sampling time.
#[derive(Clone, Default)]
pub struct Sample {
    pub time_ps: f64,
    pub ions: f64,
    pub count: [f64; NSTATE],
    pub sputtered: [f64; 3],
    pub vacancies: f64,
    pub interstitials: f64,
    pub mean_depth: f64,
    pub msd: f64,
    pub temperature: f64,
    pub e_reflected: f64,
    pub e_sputtered: f64,
    pub e_electronic: f64,
}

#[derive(Clone, Copy)]
pub struct Event {
    pub time_ps: f64,
    pub ion: usize,
    pub kind: &'static str,
    pub species: u8,
    pub energy_ev: f64,
    pub angle_deg: f64,
}

/// Sums over all ions as a function of the time since impact.
#[derive(Clone, Default)]
pub struct AgeBin {
    pub n: f64,
    pub count: [f64; NSTATE],
    pub sputtered: f64,
    pub ion_energy: f64,
}

pub struct AnnealResult {
    pub temperature: f64,
    pub n_start: usize,
    /// (lag in ps, MSD in Å² averaged over atoms and time origins, MSD from the first origin)
    pub msd: Vec<(f64, f64, f64)>,
    pub diffusivity_cm2s: f64,
    pub jumped: usize,
    pub left: usize,
    pub reliable: bool,
}

pub struct ReplicaResult {
    pub samples: Vec<Sample>,
    pub events: Vec<Event>,
    pub ages: Vec<AgeBin>,
    /// (final depth if retained, depth at the end of the own collision window)
    pub depths: Vec<(Option<f64>, Option<f64>)>,
    pub anneal: Vec<AnnealResult>,
    pub surface_area_cm2: f64,
    pub atoms: usize,
}

/// Mean atomic number of the target.
const Z_TARGET: f64 = 25.9;

/// Lindhard–Scharff electronic stopping cross section (eV·Å²) of a projectile with atomic
/// number `z1`, mass `m1` (amu) and energy `e` (eV).
/// The prefactor is 3.83e-15 eV·cm² = 38.3 eV·Å² for E in keV.
pub fn stopping_cross_section(z1: f64, m1: f64, e: f64) -> f64 {
    38.3 * z1.powf(7.0 / 6.0) * Z_TARGET
        / (z1.powf(2.0 / 3.0) + Z_TARGET.powf(2.0 / 3.0)).powf(1.5)
        * (e / 1000.0 / m1).sqrt()
}

/// Electronic stopping as a friction force; returns the energy removed (eV).
pub fn electronic_stopping(s: &mut System, density: f64, z_surf: f64, dt: f64, scale: f64) -> f64 {
    let mut lost = 0.0;
    for i in 0..s.len() {
        // No electron gas above the surface.
        if s.frozen[i] || s.pos[i][2] > z_surf + 1.0 {
            continue;
        }
        let sp = s.kind[i] as usize;
        let e = kinetic(&s.vel[i], MASS[sp]);
        if e < ELEC_MIN {
            continue;
        }
        let se = scale * stopping_cross_section(ZNUM[sp], MASS[sp], e);
        let v = s.vel[i].iter().map(|x| x * x).sum::<f64>().sqrt();
        let dv = density * se * ACC / MASS[sp] * dt;
        let f = (1.0 - dv / v).max(0.0);
        for k in 0..3 {
            s.vel[i][k] *= f;
        }
        lost += e * (1.0 - f * f);
    }
    lost
}

fn has_metal_neighbor(s: &System, i: usize, rc: f64) -> bool {
    (0..s.len()).any(|j| {
        j != i && s.kind[j] != N && {
            let d = s.delta(&s.pos[i], &s.pos[j]);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < rc * rc
        }
    })
}

/// An atom that has left the slab.
pub struct Escaped {
    pub id: usize,
    pub species: u8,
    pub energy: f64,
    pub angle: f64,
    pub top: bool,
    pub pos: V3,
    pub vel: V3,
}

/// Removes atoms that are leaving through the top (no more interaction with the metal) or bottom.
pub fn collect_escaped(s: &mut System, pot: &Potential, z_surf: f64) -> Vec<Escaped> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let z = s.pos[i][2];
        let vz = s.vel[i][2];
        let rc = if s.kind[i] == N { NM_RC } else { pot.rc_metal };
        let top = vz > 0.0 && z > z_surf + 4.0 && (z > z_surf + 20.0 || !has_metal_neighbor(s, i, rc));
        let bottom = vz < 0.0 && z < -3.0;
        if top || bottom {
            let e = kinetic(&s.vel[i], MASS[s.kind[i] as usize]);
            let v = s.vel[i].iter().map(|x| x * x).sum::<f64>().sqrt();
            let angle = (vz.abs() / v.max(1e-12)).min(1.0).acos().to_degrees();
            out.push(Escaped { id: s.id[i], species: s.kind[i], energy: e, angle, top, pos: s.pos[i], vel: s.vel[i] });
            s.remove(i);
        } else {
            i += 1;
        }
    }
    out
}

fn write_xyz(w: &mut impl Write, s: &System, z_surf: f64, comment: &str) -> std::io::Result<()> {
    writeln!(w, "{}", s.len())?;
    writeln!(
        w,
        "Lattice=\"{} 0 0 0 {} 0 0 0 {}\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:depth:R:1 {comment}",
        s.box_len[0], s.box_len[1], z_surf + 30.0
    )?;
    for i in 0..s.len() {
        let p = s.pos[i];
        writeln!(w, "{} {:.4} {:.4} {:.4} {:.3}", NAMES[s.kind[i] as usize], p[0], p[1], p[2], z_surf - p[2])?;
    }
    Ok(())
}

pub fn run_replica(
    cfg: &Config,
    pot: &Potential,
    a0: f64,
    thermal_scale: &[f64],
    replica: usize,
) -> std::io::Result<ReplicaResult> {
    let mut rng = Rng::new(cfg.seed.wrapping_add(1000 * replica as u64 + 17));
    let Slab { mut sys, sites, z_surf, z_bath } =
        structure::slab(pot, cfg.cells, a0, cfg.temperature, cfg.equil_fs, &mut rng);
    let atoms = sys.len();
    let density = 4.0 / (a0 * a0 * a0);
    let lattice = Lattice::new(sites, sys.box_len);
    let (z_lo, z_hi) = (0.75 * a0, z_surf - 2.2);
    let area_cm2 = sys.box_len[0] * sys.box_len[1] * 1e-16;

    let mut traj = std::io::BufWriter::new(std::fs::File::create(format!(
        "{}/trajectory_replica{}.xyz",
        cfg.out, replica
    ))?);
    write_xyz(&mut traj, &sys, z_surf, "ions=0")?;

    let window = cfg.cascade_fs + cfg.cool_fs;
    let per_ion = (window / cfg.sample_fs).round() as usize;
    let mut tracks: Vec<IonTrack> = Vec::new();
    let mut by_id: HashMap<usize, usize> = HashMap::new();
    let mut samples = vec![Sample { temperature: sys.temperature_of(|_| true), ..Default::default() }];
    let mut events = Vec::new();
    let mut ages = vec![AgeBin::default(); per_ion];
    let mut sputtered = [0.0; 3];
    let (mut e_ref, mut e_sp, mut e_el) = (0.0, 0.0, 0.0);
    // Graphical output is recorded for the first target only.
    let mut recorder = (cfg.movie && replica == 0)
        .then(|| Recorder::new(&sys, z_surf, cfg.energy_ev, cfg.angle_deg, cfg.temperature, window));
    let mut shown = [0u16; 5];

    for ion in 0..cfg.ions {
        let t0 = ion as f64 * window;
        // Launch point above the highest atom still bound to the surface.
        let top = sys.pos.iter().map(|p| p[2]).filter(|z| *z < z_surf + 6.0).fold(z_surf, f64::max);
        let theta = cfg.angle_deg.to_radians();
        let phi = 2.0 * std::f64::consts::PI * rng.uniform();
        let v = speed(cfg.energy_ev, MASS[N as usize]);
        let pos = [rng.uniform() * sys.box_len[0], rng.uniform() * sys.box_len[1], top + LAUNCH_HEIGHT];
        let vel = [v * theta.sin() * phi.cos(), v * theta.sin() * phi.sin(), -v * theta.cos()];
        let id = sys.add(N, pos, vel);
        by_id.insert(id, tracks.len());
        tracks.push(IonTrack::new(id, t0));
        sys.compute_forces(pot);
        let mut window_sputtered = 0.0;

        let mut t = 0.0;
        if let Some(r) = &mut recorder {
            r.start_ion(ion + 1);
            r.observe(&sys, 0.0, t0, ion + 1, shown);
        }
        for k in 1..=per_ion {
            let target = k as f64 * cfg.sample_fs;
            while t < target - 1e-9 {
                let mut dt = sys.adaptive_dt(cfg.dt_max, cfg.dx_max);
                let remaining = target - t;
                // Land exactly on the sampling time without producing tiny steps.
                if dt >= remaining {
                    dt = remaining;
                } else if 2.0 * dt > remaining {
                    dt = 0.5 * remaining;
                }
                sys.step(pot, dt);
                if cfg.electronic {
                    e_el += electronic_stopping(&mut sys, density, z_surf, dt, cfg.stop_scale);
                }
                if t < cfg.cascade_fs {
                    sys.berendsen(cfg.temperature, 100.0, dt, |s, i| s.pos[i][2] < z_bath);
                } else {
                    sys.berendsen(cfg.temperature, 100.0, dt, |s, i| s.pos[i][2] < z_surf + 2.0);
                }
                t += dt;
                if let Some(r) = &mut recorder {
                    r.observe(&sys, t, t0 + t, ion + 1, shown);
                }
            }
            let now = t0 + target;
            let escaped = collect_escaped(&mut sys, pot, z_surf);
            if !escaped.is_empty() {
                sys.compute_forces(pot);
            }
            for x in escaped {
                if let Some(r) = &mut recorder {
                    r.escaped(x.id, x.species, x.pos, x.vel, x.top, now);
                }
                if x.species == N {
                    let tr = &mut tracks[by_id[&x.id]];
                    let own = x.id == id;
                    let (state, label) = if !x.top {
                        (State::Transmitted, "transmitted")
                    } else if own {
                        e_ref += x.energy;
                        (State::Reflected, "reflected")
                    } else {
                        (State::Desorbed, "desorbed")
                    };
                    tr.state = state;
                    events.push(Event { time_ps: now / 1000.0, ion: ion + 1, kind: label, species: N, energy_ev: x.energy, angle_deg: x.angle });
                } else if x.top {
                    sputtered[x.species as usize] += 1.0;
                    window_sputtered += 1.0;
                    e_sp += x.energy;
                    events.push(Event { time_ps: now / 1000.0, ion: ion + 1, kind: "sputtered", species: x.species, energy_ev: x.energy, angle_deg: x.angle });
                }
            }

            let defects = lattice.analyse(&sys, z_lo, z_hi);
            let mut s = Sample {
                time_ps: now / 1000.0,
                ions: (ion + 1) as f64,
                sputtered,
                vacancies: defects.vacancies.len() as f64,
                interstitials: defects.interstitials as f64,
                temperature: sys.temperature_of(|i| sys.pos[i][2] < z_surf + 2.0),
                e_reflected: e_ref,
                e_sputtered: e_sp,
                e_electronic: e_el,
                ..Default::default()
            };
            let index: HashMap<usize, usize> =
                (0..sys.len()).filter(|&i| sys.kind[i] == N).map(|i| (sys.id[i], i)).collect();
            let (mut nd, mut nm) = (0.0, 0.0);
            for tr in &mut tracks {
                if let Some(&i) = index.get(&tr.atom_id) {
                    tr.update(&sys, i, now, z_surf, &defects.vacancies);
                    if tr.state.implanted() {
                        s.mean_depth += tr.depth;
                        nd += 1.0;
                        if let Some(a) = tr.anchor {
                            let p = sys.unwrapped(i);
                            s.msd += (0..3).map(|c| (p[c] - a[c]).powi(2)).sum::<f64>();
                            nm += 1.0;
                        }
                    }
                }
                s.count[tr.state as usize] += 1.0;
            }
            if nd > 0.0 {
                s.mean_depth /= nd;
            }
            if nm > 0.0 {
                s.msd /= nm;
            }
            if let Some(r) = &mut recorder {
                for tr in &tracks {
                    r.set_n_state(tr.atom_id, tr.state);
                }
                let n = |st: State| s.count[st as usize] as u16;
                let trapped = n(State::TrappedLattice) + n(State::TrappedVacancy);
                shown = [
                    trapped + n(State::Diffusing),
                    trapped,
                    n(State::Diffusing),
                    n(State::Reflected),
                    s.sputtered.iter().sum::<f64>() as u16,
                ];
            }
            samples.push(s);

            let cur = tracks.last().expect("current ion");
            let bin = &mut ages[k - 1];
            bin.n += 1.0;
            bin.count[cur.state as usize] += 1.0;
            bin.sputtered += window_sputtered;
            if let Some(&i) = index.get(&cur.atom_id) {
                bin.ion_energy += kinetic(&sys.vel[i], MASS[N as usize]);
            }
        }
        let cur = tracks.last_mut().expect("current ion");
        if cur.state.implanted() {
            cur.range_depth = Some(cur.depth);
        }
        if (ion + 1) % 10 == 0 || ion + 1 == cfg.ions {
            write_xyz(&mut traj, &sys, z_surf, &format!("ions={}", ion + 1))?;
            let last = samples.last().expect("sample");
            println!(
                "  replica {replica}: ion {:>4}/{}  implanted {:>4}  reflected {:>4}  sputtered {:>4}",
                ion + 1,
                cfg.ions,
                tracks.iter().filter(|t| t.state.implanted()).count(),
                last.count[State::Reflected as usize],
                sputtered.iter().sum::<f64>()
            );
        }
    }
    traj.flush()?;
    if let Some(mut r) = recorder {
        r.finish(&sys, cfg.ions as f64 * window, cfg.ions, shown);
        r.movie.save(&format!("{}/movie.bin", cfg.out))?;
    }

    let depths = tracks
        .iter()
        .map(|t| ((!t.state.gone()).then_some(t.depth), t.range_depth))
        .collect();

    let mut anneal_results = Vec::new();
    if cfg.anneal_ps > 0.0 {
        for (k, &temp) in cfg.anneal_temps.iter().enumerate() {
            anneal_results.push(anneal(cfg, pot, &sys, temp, thermal_scale[k], z_surf, &mut rng));
            println!("  replica {replica}: annealing at {temp} K finished");
        }
    }

    Ok(ReplicaResult {
        samples,
        events,
        ages,
        depths,
        anneal: anneal_results,
        surface_area_cm2: area_cm2,
        atoms,
    })
}

/// Isothermal run of the implanted target; measures the mean square displacement of N.
fn anneal(
    cfg: &Config,
    pot: &Potential,
    start: &System,
    temp: f64,
    scale: f64,
    z_surf: f64,
    rng: &mut Rng,
) -> AnnealResult {
    let mut s = start.clone();
    // In-plane thermal expansion.
    for k in 0..2 {
        s.box_len[k] *= scale;
    }
    for p in &mut s.pos {
        p[0] *= scale;
        p[1] *= scale;
    }
    s.invalidate();
    // Velocities at twice the target temperature equipartition to roughly the target.
    s.thermalize(temp, rng);
    s.compute_forces(pot);
    let dt = 1.5;
    let heat_steps = 2000; // 3 ps
    let every = 134; // about 0.2 ps
    let nframes = (cfg.anneal_ps * 1000.0 / (every as f64 * dt)).round() as usize;
    let mut ids: Vec<usize> = Vec::new();
    let mut frames: Vec<Vec<Option<V3>>> = Vec::new();
    let total = heat_steps + nframes * every;
    let mut left = 0;
    for step in 0..=total {
        if step >= heat_steps && (step - heat_steps) % every == 0 {
            let index: HashMap<usize, usize> =
                (0..s.len()).filter(|&i| s.kind[i] == N).map(|i| (s.id[i], i)).collect();
            if ids.is_empty() {
                ids = index
                    .iter()
                    .filter(|(_, &i)| z_surf - s.pos[i][2] > IMPLANT_DEPTH)
                    .map(|(&id, _)| id)
                    .collect();
                ids.sort_unstable();
            }
            frames.push(ids.iter().map(|id| index.get(id).map(|&i| s.unwrapped(i))).collect());
        }
        if step == total {
            break;
        }
        s.step(pot, dt);
        s.berendsen(temp, 200.0, dt, |s, i| s.pos[i][2] < z_surf + 2.0);
        if step % 100 == 99 {
            let gone = collect_escaped(&mut s, pot, z_surf);
            if !gone.is_empty() {
                left += gone.iter().filter(|x| x.species == N && step >= heat_steps).count();
                s.compute_forces(pot);
            }
        }
    }
    let d2 = |a: &V3, b: &V3| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>();
    let mut msd = Vec::new();
    for lag in 0..frames.len() {
        let (mut sum, mut n) = (0.0, 0.0);
        let (mut sum0, mut n0) = (0.0, 0.0);
        for origin in 0..frames.len() - lag {
            for (a, b) in frames[origin].iter().zip(&frames[origin + lag]) {
                if let (Some(a), Some(b)) = (a, b) {
                    sum += d2(a, b);
                    n += 1.0;
                    if origin == 0 {
                        sum0 += d2(a, b);
                        n0 += 1.0;
                    }
                }
            }
        }
        msd.push((
            lag as f64 * every as f64 * dt / 1000.0,
            if n > 0.0 { sum / n } else { 0.0 },
            if n0 > 0.0 { sum0 / n0 } else { 0.0 },
        ));
    }
    // Einstein relation MSD = 6 D t, fitted between 10 % and 50 % of the run.
    let fit: Vec<(f64, f64)> = msd[msd.len() / 10..=msd.len() / 2].iter().map(|m| (m.0, m.1)).collect();
    let diffusivity_cm2s = slope(&fit) / 6.0 * 1e-4; // Å²/ps → cm²/s
    let jumped = match (frames.first(), frames.last()) {
        (Some(a), Some(b)) => a
            .iter()
            .zip(b)
            .filter(|(a, b)| matches!((a, b), (Some(a), Some(b)) if d2(a, b) > 1.5 * 1.5))
            .count(),
        _ => 0,
    };
    // D is only meaningful once the atoms have, on average, moved at least one site-to-site
    // jump (a/√2, MSD ≈ 6.5 Å²); below that the slope reflects local relaxation.
    let reliable = msd[msd.len() / 2].1 >= 6.5;
    AnnealResult { temperature: temp, n_start: ids.len(), msd, diffusivity_cm2s, jumped, left, reliable }
}

fn slope(p: &[(f64, f64)]) -> f64 {
    let n = p.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let (sx, sy) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.0, a.1 + q.1));
    let (mx, my) = (sx / n, sy / n);
    let num: f64 = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum();
    let den: f64 = p.iter().map(|q| (q.0 - mx).powi(2)).sum();
    if den > 0.0 { num / den } else { 0.0 }
}
