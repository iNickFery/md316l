//! `md316l diffusion`: tracer diffusion of interstitial N in bulk Fe–Cr–Ni austenite.
//!
//! Hops of N are rare events that a bombardment run of ~100 ps cannot sample. Here a small
//! periodic crystal containing a few N atoms is followed for a long time at high temperature.
//! D comes from the slope of the mean-square displacement (averaged over time origins), its
//! uncertainty from independent replicas, and the activation energy from an Arrhenius fit.

use crate::config::Config;
use crate::potential::{self, Potential};
use crate::rng::Rng;
use crate::structure;
use crate::system::System;
use crate::units::*;
use crate::validate::both;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::{register_font, FontStyle};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

type Res = Result<(), Box<dyn std::error::Error>>;

const CELLS: usize = 4;
const N_ATOMS: usize = 8;
const DT: f64 = 1.5;
/// Interval between stored configurations (fs).
const SAMPLE_FS: f64 = 500.0;
/// Time constant of the weak thermostat (fs).
const TAU: f64 = 2000.0;

#[derive(Clone, Copy)]
struct Run {
    t: f64,
    replica: usize,
    /// Tracer diffusion coefficient (cm²/s).
    d: f64,
    /// Mean-square displacement of N at the start and the end of the fit window (Å²).
    msd0: f64,
    msd1: f64,
    /// Mean-square displacement of the metal atoms over the same lag (Å²).
    metal: f64,
}

impl Run {
    fn line(&self) -> String {
        format!("{},{},{:.6e},{:.4},{:.4},{:.4}", self.t, self.replica, self.d, self.msd0, self.msd1, self.metal)
    }

    fn parse(l: &str) -> Option<Run> {
        let v: Vec<f64> = l.split(',').map(|x| x.parse().ok()).collect::<Option<_>>()?;
        (v.len() == 6).then(|| Run { t: v[0], replica: v[1] as usize, d: v[2], msd0: v[3], msd1: v[4], metal: v[5] })
    }
}

/// Crystal with `N_ATOMS` nitrogen atoms on random, well separated octahedral sites.
fn crystal(a: f64, rng: &mut Rng) -> System {
    let mut s = structure::fcc([CELLS; 3], a, rng, true);
    let origin = s.pos[0];
    let mut placed: Vec<V3> = Vec::new();
    while placed.len() < N_ATOMS {
        let cell: [usize; 3] = std::array::from_fn(|_| (rng.uniform() * CELLS as f64) as usize % CELLS);
        let p: V3 = std::array::from_fn(|k| origin[k] + (cell[k] as f64 + if k == 0 { 0.5 } else { 0.0 }) * a);
        let far = placed.iter().all(|q| s.delta(&p, q).iter().map(|x| x * x).sum::<f64>() > (1.2 * a).powi(2));
        if far {
            placed.push(p);
        }
    }
    for p in placed {
        s.add(N, p, [0.0; 3]);
    }
    s
}

fn simulate(pot: &Potential, a: f64, t: f64, replica: usize, run_ps: f64, seed: u64) -> Run {
    let mut rng = Rng::new(seed.wrapping_add(104_729 * replica as u64 + t as u64));
    let mut s = crystal(a, &mut rng);
    s.thermalize(2.0 * t, &mut rng);
    s.compute_forces(pot);
    for _ in 0..(10_000.0 / DT) as usize {
        s.step(pot, DT);
        s.berendsen(t, 200.0, DT, |_, _| true);
    }
    let samples = (run_ps * 1000.0 / SAMPLE_FS).round() as usize;
    let stride = (SAMPLE_FS / DT).round() as usize;
    // Positions of the N atoms and of the metal atoms, each in the order of their identifiers.
    let record = |s: &System| -> (Vec<V3>, Vec<V3>) {
        let mut order: Vec<usize> = (0..s.len()).collect();
        order.sort_by_key(|&i| s.id[i]);
        let all: Vec<V3> = order.iter().map(|&i| s.pos[i]).collect();
        let n_metal = s.len() - N_ATOMS;
        (all[n_metal..].to_vec(), all[..n_metal].to_vec())
    };
    // Trajectories are made continuous by adding minimum-image displacements between samples;
    // all stored positions are relative to the centre of the metal atoms.
    let (mut prev_n, mut prev_m) = record(&s);
    let (mut cont_n, mut cont_m) = (prev_n.clone(), prev_m.clone());
    let centre = |m: &[V3]| -> V3 { std::array::from_fn(|k| m.iter().map(|p| p[k]).sum::<f64>() / m.len() as f64) };
    let mut traj_n: Vec<Vec<V3>> = Vec::with_capacity(samples + 1);
    let mut traj_m: Vec<Vec<V3>> = Vec::with_capacity(samples + 1);
    let push = |traj_n: &mut Vec<Vec<V3>>, traj_m: &mut Vec<Vec<V3>>, n: &[V3], m: &[V3]| {
        let c = centre(m);
        let rel = |v: &[V3]| v.iter().map(|p| std::array::from_fn(|k| p[k] - c[k])).collect::<Vec<V3>>();
        traj_n.push(rel(n));
        traj_m.push(rel(m));
    };
    push(&mut traj_n, &mut traj_m, &cont_n, &cont_m);
    for _ in 0..samples {
        for _ in 0..stride {
            s.step(pot, DT);
            s.berendsen(t, TAU, DT, |_, _| true);
        }
        let (now_n, now_m) = record(&s);
        for (cont, (now, prev)) in [(&mut cont_n, (&now_n, &prev_n)), (&mut cont_m, (&now_m, &prev_m))] {
            for i in 0..cont.len() {
                let d = s.delta(&now[i], &prev[i]);
                for k in 0..3 {
                    cont[i][k] += d[k];
                }
            }
        }
        prev_n = now_n;
        prev_m = now_m;
        push(&mut traj_n, &mut traj_m, &cont_n, &cont_m);
    }
    // MSD averaged over all time origins; linear fit between 5 % and 30 % of the run.
    let msd = |traj: &[Vec<V3>], lag: usize| -> f64 {
        let mut sum = 0.0;
        let mut n = 0usize;
        for o in 0..traj.len() - lag {
            for (a, b) in traj[o].iter().zip(&traj[o + lag]) {
                sum += (0..3).map(|k| (b[k] - a[k]).powi(2)).sum::<f64>();
                n += 1;
            }
        }
        sum / n as f64
    };
    let (l0, l1) = ((samples / 20).max(1), (samples * 3 / 10).max(2));
    let points: Vec<(f64, f64)> =
        (0..=20).map(|j| l0 + j * (l1 - l0) / 20).map(|l| (l as f64 * SAMPLE_FS, msd(&traj_n, l))).collect();
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1).sum::<f64>() / n;
    let slope = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
        / points.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    // 1 Å²/fs = 0.1 cm²/s.
    Run { t, replica, d: slope / 6.0 * 0.1, msd0: points[0].1, msd1: points[points.len() - 1].1, metal: msd(&traj_m, l1) }
}

struct Point {
    t: f64,
    d: f64,
    se: f64,
    msd1: f64,
    metal: f64,
    n: usize,
    /// Included in the Arrhenius fit.
    used: bool,
}

pub fn run(cfg: &Config) -> Res {
    let start = std::time::Instant::now();
    let pot = Potential::load(&cfg.potential, &potential::scaled_morse(cfg.morse_scale))?;
    std::fs::create_dir_all(&cfg.out)?;
    let temps = &cfg.diff_temps;
    // Finished runs are kept in a journal so that an interrupted calculation can continue.
    let signature = format!("# ps={} seed={} morse={} potential={}", cfg.diff_ps, cfg.seed, cfg.morse_scale, cfg.potential);
    let journal = format!("{}/diffusion_runs.csv", cfg.out);
    let old = std::fs::read_to_string(&journal).unwrap_or_default();
    let mut done: Vec<Run> = if old.lines().next() == Some(signature.as_str()) {
        old.split_inclusive('\n').filter(|l| l.ends_with('\n')).filter_map(|l| Run::parse(l.trim_end())).collect()
    } else {
        Vec::new()
    };
    let header = "temperature_K,replica,D_cm2_s,msd_fit_start_A2,msd_fit_end_A2,metal_msd_A2";
    let write_journal = |runs: &[Run]| -> std::io::Result<()> {
        let body: String = runs.iter().map(|r| r.line() + "\n").collect();
        std::fs::write(&journal, format!("{signature}\n{header}\n{body}"))
    };
    write_journal(&done)?;

    let lattice: Vec<f64> = temps.iter().map(|&t| structure::lattice_constant(&pot, t, cfg.seed)).collect();
    let todo: Vec<(usize, usize)> = (0..cfg.replicas)
        .flat_map(|r| (0..temps.len()).map(move |i| (i, r)))
        .filter(|&(i, r)| !done.iter().any(|d| d.t == temps[i] && d.replica == r))
        .collect();
    println!(
        "Bulk diffusion: {} metal + {N_ATOMS} N atoms, {} temperatures x {} replicas, {} ps each",
        4 * CELLS * CELLS * CELLS,
        temps.len(),
        cfg.replicas,
        cfg.diff_ps
    );
    let next = AtomicUsize::new(0);
    let shared = Mutex::new(done);
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads.max(1) {
            scope.spawn(|| loop {
                let Some(&(i, r)) = todo.get(next.fetch_add(1, Ordering::SeqCst)) else { break };
                let result = simulate(&pot, lattice[i], temps[i], r, cfg.diff_ps, cfg.seed);
                let mut runs = shared.lock().expect("lock");
                runs.push(result);
                write_journal(&runs).expect("write journal");
                println!(
                    "  T = {:.0} K, replica {r}: D = {:.2e} cm²/s, N MSD {:.1} Å², metal MSD {:.2} Å²  ({:.0} s)",
                    result.t,
                    result.d,
                    result.msd1,
                    result.metal,
                    start.elapsed().as_secs_f64()
                );
            });
        }
    });
    done = shared.into_inner()?;

    let points: Vec<Point> = temps
        .iter()
        .map(|&t| {
            let r: Vec<&Run> = done.iter().filter(|d| d.t == t && d.replica < cfg.replicas).collect();
            let n = r.len() as f64;
            let d = r.iter().map(|x| x.d).sum::<f64>() / n;
            let var = r.iter().map(|x| (x.d - d).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
            let msd1 = r.iter().map(|x| x.msd1).sum::<f64>() / n;
            let metal = r.iter().map(|x| x.metal).sum::<f64>() / n;
            let se = (var / n).sqrt();
            // Diffusive (N travels beyond neighbouring sites, 6.5 Å²), solid host, finite error.
            let used = msd1 >= 6.5 && metal < 1.5 && d > 0.0 && r.len() > 1;
            Point { t, d, se, msd1, metal, n: r.len(), used }
        })
        .collect();

    // Weighted least squares of ln D against 1/kT.
    let fit: Vec<(f64, f64, f64)> = points
        .iter()
        .filter(|p| p.used)
        .map(|p| {
            // A floor of 10 % keeps a single lucky small scatter from dominating the fit.
            let rel = (p.se / p.d).max(0.10);
            (1.0 / (KB * p.t), p.d.ln(), 1.0 / (rel * rel))
        })
        .collect();
    let arrhenius = (fit.len() >= 3).then(|| {
        let sw: f64 = fit.iter().map(|f| f.2).sum();
        let mx = fit.iter().map(|f| f.2 * f.0).sum::<f64>() / sw;
        let my = fit.iter().map(|f| f.2 * f.1).sum::<f64>() / sw;
        let sxx: f64 = fit.iter().map(|f| f.2 * (f.0 - mx).powi(2)).sum();
        let slope = fit.iter().map(|f| f.2 * (f.0 - mx) * (f.1 - my)).sum::<f64>() / sxx;
        let intercept = my - slope * mx;
        let chi2: f64 = fit.iter().map(|f| f.2 * (f.1 - intercept - slope * f.0).powi(2)).sum();
        // Errors are enlarged if the points scatter more than their error bars suggest.
        let scale = (chi2 / (fit.len() as f64 - 2.0)).max(1.0);
        let se_slope = (scale / sxx).sqrt();
        let se_intercept = (scale * (1.0 / sw + mx * mx / sxx)).sqrt();
        (-slope, se_slope, intercept.exp(), se_intercept)
    });

    let mut text = format!(
        "Tracer diffusion of N in Fe70Cr18Ni12 (bulk, {} metal + {N_ATOMS} N atoms, {} ps per run)\n\n\
         T (K)   runs   D (cm²/s)      std. error   N MSD at fit end (Å²)   metal MSD (Å²)   in fit\n",
        4 * CELLS * CELLS * CELLS,
        cfg.diff_ps
    );
    for p in &points {
        text += &format!(
            "{:>5.0}   {:>4}   {:>10.3e}   {:>10.2e}   {:>21.1}   {:>14.2}   {}\n",
            p.t, p.n, p.d, p.se, p.msd1, p.metal, if p.used { "yes" } else { "no" }
        );
    }
    match arrhenius {
        Some((ea, se, d0, se_ln)) => {
            text += &format!(
                "\nArrhenius fit D = D0 exp(-Ea/kT):  Ea = {ea:.2} ± {se:.2} eV,  D0 = {d0:.2e} cm²/s (factor {:.1})\n",
                se_ln.exp()
            )
        }
        None => text += "\nFewer than three diffusive temperatures: no Arrhenius fit.\n",
    }
    std::fs::write(format!("{}/diffusion_bulk.txt", cfg.out), &text)?;
    println!("\n{text}");
    register_font("sans-serif", FontStyle::Normal, include_bytes!("../assets/DejaVuSans.ttf"))
        .map_err(|_| "cannot load the embedded font")?;
    let fit_line = arrhenius.map(|a| (a.0, a.1, a.2));
    both!(format!("{}/diffusion_arrhenius", cfg.out), (1600, 1000), figure, &points, fit_line);
    println!("Wall time {:.0} s; results in {}/", start.elapsed().as_secs_f64(), cfg.out);
    Ok(())
}

fn figure<DB: DrawingBackend>(
    root: DrawingArea<DB, Shift>,
    k: u32,
    points: &[Point],
    fit: Option<(f64, f64, f64)>,
) -> Res
where
    DB::ErrorType: 'static,
{
    let ki = k as i32;
    let shown: Vec<&Point> = points.iter().filter(|p| p.d > 0.0).collect();
    if shown.is_empty() {
        return Ok(());
    }
    let x = |t: f64| 1000.0 / t;
    let xs: Vec<f64> = shown.iter().map(|p| x(p.t)).collect();
    let (x0, x1) = (
        xs.iter().cloned().fold(f64::INFINITY, f64::min) - 0.03,
        xs.iter().cloned().fold(0.0, f64::max) + 0.03,
    );
    let lo = shown.iter().map(|p| (p.d - 1.96 * p.se).max(p.d * 0.3)).fold(f64::INFINITY, f64::min) * 0.5;
    let hi = shown.iter().map(|p| p.d + 1.96 * p.se).fold(0.0, f64::max) * 2.0;
    root.fill(&WHITE)?;
    let mut c = ChartBuilder::on(&root)
        .caption("N diffusion in bulk Fe70Cr18Ni12: Arrhenius plot", ("sans-serif", 38 * k))
        .margin(30 * k)
        .x_label_area_size(70 * k)
        .y_label_area_size(140 * k)
        .build_cartesian_2d(x0..x1, (lo..hi).log_scale())?;
    c.configure_mesh()
        .x_desc("1000 / T (1/K)")
        .y_desc("D (cm²/s)")
        .y_label_formatter(&|v| format!("{v:.0e}"))
        .label_style(("sans-serif", 24 * k))
        .axis_desc_style(("sans-serif", 28 * k))
        .light_line_style(WHITE)
        .bold_line_style(RGBColor(224, 224, 224))
        .draw()?;
    let blue = RGBColor(0, 114, 178);
    if let Some((ea, se, d0)) = fit {
        let line = (0..=50).map(|i| {
            let v = x0 + (x1 - x0) * i as f64 / 50.0;
            (v, d0 * (-ea * v / 1000.0 / KB).exp())
        });
        c.draw_series(LineSeries::new(line.filter(|p| p.1 > lo && p.1 < hi), blue.stroke_width(4 * k)))?
            .label(format!("fit: Ea = {ea:.2} ± {se:.2} eV"))
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 34 * ki, y)], blue.stroke_width(4 * k)));
    }
    for (used, label, style) in [(true, "MD (95 % CI)", BLACK.filled()), (false, "MD, not diffusive: excluded", BLACK.stroke_width(2 * k))] {
        let set: Vec<&&Point> = shown.iter().filter(|p| p.used == used).collect();
        if set.is_empty() {
            continue;
        }
        c.draw_series(set.iter().map(|p| {
            ErrorBar::new_vertical(x(p.t), (p.d - 1.96 * p.se).max(lo), p.d, (p.d + 1.96 * p.se).min(hi), BLACK.stroke_width(3 * k), 16 * k)
        }))?;
        c.draw_series(set.iter().map(|p| Circle::new((x(p.t), p.d), 10 * ki, style)))?
            .label(label)
            .legend(move |(x, y)| Circle::new((x + 17 * ki, y), 10 * ki, style));
    }
    c.configure_series_labels()
        .position(SeriesLabelPosition::UpperRight)
        .label_font(("sans-serif", 28 * k))
        .legend_area_size(48 * k)
        .margin(18 * k)
        .border_style(RGBColor(190, 190, 190))
        .draw()?;
    root.present()?;
    Ok(())
}
