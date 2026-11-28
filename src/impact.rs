//! Independent single impacts on pristine (thermally equilibrated) surfaces.
//!
//! This is the zero-fluence limit: every ion hits a fresh copy of a prepared slab at a random
//! point with a random azimuth. The results are statistically independent and can be compared
//! directly with binary-collision codes, which also treat an undamaged target.

use crate::analysis::{Lattice, IMPLANT_DEPTH};
use crate::config::Config;
use crate::implant::{collect_escaped, electronic_stopping, LAUNCH_HEIGHT};
use crate::potential::{self, Potential};
use crate::rng::Rng;
use crate::structure::{self, Slab};
use crate::units::*;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Default)]
struct Outcome {
    base: usize,
    fate: &'static str,
    /// Depth of a retained ion below the surface at the end of the run (Å).
    depth: f64,
    e_reflected: f64,
    angle_reflected: f64,
    sputtered: [u32; 3],
    e_sputtered: f64,
    e_electronic: f64,
    vacancies: usize,
}

const HEADER: &str = "ion,base,fate,depth_A,e_reflected_eV,angle_reflected_deg,sput_Fe,sput_Ni,sput_Cr,e_sputtered_eV,e_electronic_eV,new_vacancies";

impl Outcome {
    fn line(&self, i: usize) -> String {
        format!(
            "{i},{},{},{:.3},{:.3},{:.2},{},{},{},{:.3},{:.3},{}",
            self.base, self.fate, self.depth, self.e_reflected, self.angle_reflected,
            self.sputtered[0], self.sputtered[1], self.sputtered[2], self.e_sputtered, self.e_electronic, self.vacancies
        )
    }

    fn parse(line: &str) -> Option<(usize, Outcome)> {
        let v: Vec<&str> = line.split(',').collect();
        if v.len() != 12 {
            return None;
        }
        let fate = ["implanted", "reflected", "adsorbed", "transmitted"].into_iter().find(|f| *f == v[2])?;
        let o = Outcome {
            base: v[1].parse().ok()?,
            fate,
            depth: v[3].parse().ok()?,
            e_reflected: v[4].parse().ok()?,
            angle_reflected: v[5].parse().ok()?,
            sputtered: [v[6].parse().ok()?, v[7].parse().ok()?, v[8].parse().ok()?],
            e_sputtered: v[9].parse().ok()?,
            e_electronic: v[10].parse().ok()?,
            vacancies: v[11].parse().ok()?,
        };
        Some((v[0].parse().ok()?, o))
    }
}

/// A prepared target.
struct Base {
    slab: Slab,
    lattice: Lattice,
    /// Defects already present because of thermal vibration.
    vac0: usize,
}

fn single(cfg: &Config, pot: &Potential, base: &Base, a0: f64, ion: usize) -> Outcome {
    let mut rng = Rng::new(cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(ion as u64 + 1));
    let z_surf = base.slab.z_surf;
    let z_bath = base.slab.z_bath;
    let mut s = base.slab.sys.clone();
    let density = 4.0 / (a0 * a0 * a0);
    let top = s.pos.iter().map(|p| p[2]).filter(|z| *z < z_surf + 6.0).fold(z_surf, f64::max);
    let theta = cfg.angle_deg.to_radians();
    let phi = 2.0 * std::f64::consts::PI * rng.uniform();
    let v = speed(cfg.energy_ev, MASS[N as usize]);
    let pos = [rng.uniform() * s.box_len[0], rng.uniform() * s.box_len[1], top + LAUNCH_HEIGHT];
    let vel = [v * theta.sin() * phi.cos(), v * theta.sin() * phi.sin(), -v * theta.cos()];
    let id = s.add(N, pos, vel);
    s.invalidate();
    s.compute_forces(pot);

    let mut out = Outcome::default();
    let mut t = 0.0;
    let mut next_check = cfg.sample_fs;
    while t < cfg.cascade_fs - 1e-9 {
        let mut dt = s.adaptive_dt(cfg.dt_max, cfg.dx_max);
        let remaining = next_check.min(cfg.cascade_fs) - t;
        if dt >= remaining {
            dt = remaining;
        } else if 2.0 * dt > remaining {
            dt = 0.5 * remaining;
        }
        s.step(pot, dt);
        if cfg.electronic {
            out.e_electronic += electronic_stopping(&mut s, density, z_surf, dt, cfg.stop_scale);
        }
        s.berendsen(cfg.temperature, 100.0, dt, |s, i| s.pos[i][2] < z_bath);
        t += dt;
        if t >= next_check.min(cfg.cascade_fs) - 1e-9 {
            next_check += cfg.sample_fs;
            let gone = collect_escaped(&mut s, pot, z_surf);
            if !gone.is_empty() {
                s.compute_forces(pot);
            }
            for x in gone {
                if x.id == id {
                    if x.top {
                        out.fate = "reflected";
                        out.e_reflected = x.energy;
                        out.angle_reflected = x.angle;
                    } else {
                        out.fate = "transmitted";
                    }
                } else if x.top && x.species != N {
                    out.sputtered[x.species as usize] += 1;
                    out.e_sputtered += x.energy;
                }
            }
        }
    }
    if let Some(i) = (0..s.len()).find(|&i| s.id[i] == id) {
        out.depth = z_surf - s.pos[i][2];
        // An ion still moving away from the surface counts as reflected.
        out.fate = if out.depth > IMPLANT_DEPTH {
            "implanted"
        } else if s.vel[i][2] > 0.0 && out.depth < -3.0 {
            out.e_reflected = kinetic(&s.vel[i], MASS[N as usize]);
            "reflected"
        } else {
            "adsorbed"
        };
    }
    let d = base.lattice.analyse(&s, 0.75 * a0, z_surf - 2.2);
    out.vacancies = d.vacancies.len().saturating_sub(base.vac0);
    out
}

fn mean_sem(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, (var / n).sqrt())
}

pub fn run(cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let start = std::time::Instant::now();
    let pot = Potential::load(&cfg.potential, &potential::scaled_morse(cfg.morse_scale))?;
    std::fs::create_dir_all(&cfg.out)?;
    let a0 = structure::lattice_constant(&pot, cfg.temperature, cfg.seed);
    let threads = cfg.threads.max(1);

    // Prepare the targets.
    let next = AtomicUsize::new(0);
    let prepared = Mutex::new((0..cfg.bases).map(|_| None).collect::<Vec<_>>());
    std::thread::scope(|scope| {
        for _ in 0..threads.min(cfg.bases) {
            scope.spawn(|| loop {
                let b = next.fetch_add(1, Ordering::SeqCst);
                if b >= cfg.bases {
                    break;
                }
                let mut rng = Rng::new(cfg.seed.wrapping_add(7919 * b as u64 + 3));
                let slab = structure::slab(&pot, cfg.cells, a0, cfg.temperature, cfg.equil_fs, &mut rng);
                let lattice = Lattice::new(slab.sites.clone(), slab.sys.box_len);
                let vac0 = lattice.analyse(&slab.sys, 0.75 * a0, slab.z_surf - 2.2).vacancies.len();
                prepared.lock().expect("lock")[b] = Some(Base { slab, lattice, vac0 });
            });
        }
    });
    let bases: Vec<Base> = prepared.into_inner()?.into_iter().map(|b| b.expect("slab")).collect();

    // Every finished impact is appended to impacts.csv at once, so that an interrupted run
    // can be continued: the same command computes only the missing ions.
    let signature = format!(
        "{} {} {:?} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        cfg.energy_ev, cfg.angle_deg, cfg.cells, cfg.cascade_fs, cfg.dt_max, cfg.dx_max, cfg.morse_scale,
        cfg.stop_scale, cfg.electronic, cfg.seed, cfg.bases, cfg.temperature, cfg.equil_fs, cfg.sample_fs, cfg.potential
    );
    let csv_path = format!("{}/impacts.csv", cfg.out);
    let sig_path = format!("{}/signature.txt", cfg.out);
    let mut done: Vec<Option<Outcome>> = vec![None; cfg.ions];
    if std::fs::read_to_string(&sig_path).is_ok_and(|s| s == signature) {
        let text = std::fs::read_to_string(&csv_path).unwrap_or_default();
        // A line without its newline was cut off while being written.
        for line in text.split_inclusive('\n').skip(1).filter(|l| l.ends_with('\n')) {
            if let Some((i, o)) = Outcome::parse(line.trim_end()) {
                if i < cfg.ions {
                    done[i] = Some(o);
                }
            }
        }
    }
    std::fs::write(&sig_path, &signature)?;
    let mut journal = std::fs::File::create(&csv_path)?;
    writeln!(journal, "{HEADER}")?;
    for (i, o) in done.iter().enumerate() {
        if let Some(o) = o {
            writeln!(journal, "{}", o.line(i))?;
        }
    }
    let todo: Vec<usize> = (0..cfg.ions).filter(|&i| done[i].is_none()).collect();
    if todo.len() < cfg.ions {
        println!("  {} impacts taken from the earlier run", cfg.ions - todo.len());
    }
    let next = AtomicUsize::new(0);
    let shared = Mutex::new((done, journal));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some(&i) = todo.get(next.fetch_add(1, Ordering::SeqCst)) else { break };
                let b = i % cfg.bases;
                let mut o = single(cfg, &pot, &bases[b], a0, i);
                o.base = b;
                let mut guard = shared.lock().expect("lock");
                writeln!(guard.1, "{}", o.line(i)).expect("write impacts.csv");
                guard.0[i] = Some(o);
            });
        }
    });
    let results: Vec<Outcome> = shared.into_inner()?.0.into_iter().map(|o| o.expect("impact finished")).collect();

    let mut f = std::io::BufWriter::new(std::fs::File::create(&csv_path)?);
    writeln!(f, "{HEADER}")?;
    for (i, o) in results.iter().enumerate() {
        writeln!(f, "{}", o.line(i))?;
    }
    f.flush()?;

    let n = results.len() as f64;
    let flag = |fate: &str| -> (f64, f64) {
        let p = results.iter().filter(|o| o.fate == fate).count() as f64 / n;
        (p, (p * (1.0 - p) / n).sqrt())
    };
    let col = |g: &dyn Fn(&Outcome) -> f64| mean_sem(&results.iter().map(g).collect::<Vec<_>>());
    let r = flag("reflected");
    let ret = flag("implanted");
    let ads = flag("adsorbed");
    let y = col(&|o| o.sputtered.iter().sum::<u32>() as f64);
    let yfe = col(&|o| o.sputtered[0] as f64);
    let yni = col(&|o| o.sputtered[1] as f64);
    let ycr = col(&|o| o.sputtered[2] as f64);
    let re = col(&|o| if o.fate == "reflected" { o.e_reflected / cfg.energy_ev } else { 0.0 });
    let el = col(&|o| o.e_electronic);
    let vac = col(&|o| o.vacancies as f64);
    let depths: Vec<f64> = results.iter().filter(|o| o.fate == "implanted").map(|o| o.depth).collect();
    let rp = mean_sem(&depths);
    let strag = rp.1 * (depths.len() as f64).sqrt();
    let csv = format!(
        "energy_eV,angle_deg,ions,cells,window_fs,dt_max_fs,dx_max_A,morse_scale,stop_scale,seed,R,R_se,RE,RE_se,retained,retained_se,adsorbed,Y,Y_se,Y_Fe,Y_Ni,Y_Cr,Rp_A,Rp_se,straggling_A,e_electronic_eV,vacancies,vacancies_se,wall_s\n\
         {},{},{},{}x{}x{},{},{},{},{},{},{},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.5},{:.4},{:.4},{:.4},{:.3},{:.3},{:.3},{:.0}\n",
        cfg.energy_ev, cfg.angle_deg, cfg.ions, cfg.cells[0], cfg.cells[1], cfg.cells[2], cfg.cascade_fs,
        cfg.dt_max, cfg.dx_max, cfg.morse_scale, if cfg.electronic { cfg.stop_scale } else { 0.0 }, cfg.seed,
        r.0, r.1, re.0, re.1, ret.0, ret.1, ads.0, y.0, y.1, yfe.0, yni.0, ycr.0, rp.0, rp.1, strag,
        el.0, vac.0, vac.1, start.elapsed().as_secs_f64()
    );
    std::fs::write(format!("{}/summary.csv", cfg.out), &csv)?;
    println!(
        "E={} eV  R={:.3}±{:.3}  RE={:.4}  retained={:.3}  Y={:.3}±{:.3}  Rp={:.2}±{:.2} A  straggling={:.2} A  vac={:.2}  ({:.0} s)",
        cfg.energy_ev, r.0, r.1, re.0, ret.0, y.0, y.1, rp.0, rp.1, strag, vac.0, start.elapsed().as_secs_f64()
    );
    Ok(())
}
