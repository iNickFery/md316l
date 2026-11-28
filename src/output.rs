//! Averaging over replicas and writing of CSV files and the text summary.

use crate::analysis::State;
use crate::config::Config;
use crate::implant::ReplicaResult;
use crate::units::NAMES;
use std::fs::File;
use std::io::{BufWriter, Write};

/// Mean and standard error of the mean.
fn stat(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    if v.len() < 2 {
        return (m, 0.0);
    }
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, (var / n).sqrt())
}

fn create(cfg: &Config, name: &str) -> std::io::Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create(format!("{}/{name}", cfg.out))?))
}

pub fn write_all(cfg: &Config, a0: f64, res: &[ReplicaResult], wall_s: f64) -> std::io::Result<()> {
    let r = res.len();
    let area = res[0].surface_area_cm2;

    // Time series (mean per replica).
    let mut w = create(cfg, "timeseries.csv")?;
    writeln!(w, "time_ps,ions,dose_1e15_cm2,implanted,implanted_se,trapped,trapped_se,trapped_vacancy,trapped_lattice,diffusing,diffusing_se,adsorbed,in_flight,reflected,reflected_se,desorbed,transmitted,sputtered,sputtered_se,sput_Fe,sput_Cr,sput_Ni,implant_fraction,trap_fraction,diffusing_fraction,reflection_coeff,sputter_yield,vacancies,interstitials,mean_depth_A,msd_A2,temperature_K,E_reflected_eV,E_sputtered_eV,E_electronic_eV")?;
    for k in 0..res[0].samples.len() {
        let s: Vec<_> = res.iter().map(|x| &x.samples[k]).collect();
        let col = |f: &dyn Fn(&crate::implant::Sample) -> f64| stat(&s.iter().map(|q| f(q)).collect::<Vec<_>>());
        let c = |st: State| col(&|q| q.count[st as usize]);
        let implanted = col(&|q| [State::Diffusing, State::TrappedLattice, State::TrappedVacancy].iter().map(|&x| q.count[x as usize]).sum());
        let trapped = col(&|q| q.count[State::TrappedLattice as usize] + q.count[State::TrappedVacancy as usize]);
        let diff = c(State::Diffusing);
        let refl = c(State::Reflected);
        let sp = col(&|q| q.sputtered.iter().sum());
        let ions = s[0].ions;
        let per = |x: f64, y: f64| if y > 0.0 { x / y } else { 0.0 };
        // Mean depth and MSD weighted over replicas that have implanted atoms.
        let weighted = |f: &dyn Fn(&crate::implant::Sample) -> f64| {
            let v: Vec<f64> = s.iter().map(|q| f(q)).filter(|x| *x != 0.0).collect();
            if v.is_empty() { 0.0 } else { stat(&v).0 }
        };
        writeln!(
            w,
            "{:.4},{},{:.5},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.3},{:.3},{:.1},{:.2},{:.2},{:.1}",
            s[0].time_ps, ions, ions / area / 1e15,
            implanted.0, implanted.1, trapped.0, trapped.1,
            c(State::TrappedVacancy).0, c(State::TrappedLattice).0,
            diff.0, diff.1, c(State::Adsorbed).0, c(State::InFlight).0,
            refl.0, refl.1, c(State::Desorbed).0, c(State::Transmitted).0,
            sp.0, sp.1,
            col(&|q| q.sputtered[0]).0, col(&|q| q.sputtered[2]).0, col(&|q| q.sputtered[1]).0,
            per(implanted.0, ions), per(trapped.0, implanted.0), per(diff.0, implanted.0),
            per(refl.0, ions), per(sp.0, ions),
            col(&|q| q.vacancies).0, col(&|q| q.interstitials).0,
            weighted(&|q| q.mean_depth), weighted(&|q| q.msd),
            col(&|q| q.temperature).0,
            col(&|q| q.e_reflected).0, col(&|q| q.e_sputtered).0, col(&|q| q.e_electronic).0,
        )?;
    }

    // Single-ion kinetics averaged over all impacts.
    let mut w = create(cfg, "single_ion.csv")?;
    writeln!(w, "time_after_impact_ps,P_implanted,P_trapped,P_diffusing,P_adsorbed,P_in_flight,P_reflected,P_transmitted,sputtered_per_ion,mean_ion_energy_eV")?;
    for k in 0..res[0].ages.len() {
        let n: f64 = res.iter().map(|x| x.ages[k].n).sum();
        let p = |st: State| res.iter().map(|x| x.ages[k].count[st as usize]).sum::<f64>() / n;
        let trapped = p(State::TrappedLattice) + p(State::TrappedVacancy);
        writeln!(
            w,
            "{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.3}",
            (k + 1) as f64 * cfg.sample_fs / 1000.0,
            trapped + p(State::Diffusing), trapped, p(State::Diffusing), p(State::Adsorbed),
            p(State::InFlight), p(State::Reflected), p(State::Transmitted),
            res.iter().map(|x| x.ages[k].sputtered).sum::<f64>() / n,
            res.iter().map(|x| x.ages[k].ion_energy).sum::<f64>() / n,
        )?;
    }

    let mut w = create(cfg, "events.csv")?;
    writeln!(w, "replica,time_ps,ion,event,species,energy_eV,angle_from_normal_deg")?;
    for (i, x) in res.iter().enumerate() {
        for e in &x.events {
            writeln!(w, "{i},{:.3},{},{},{},{:.3},{:.2}", e.time_ps, e.ion, e.kind, NAMES[e.species as usize], e.energy_ev, e.angle_deg)?;
        }
    }

    let mut w = create(cfg, "depths.csv")?;
    writeln!(w, "replica,ion,final_depth_A,depth_after_own_cascade_A")?;
    for (i, x) in res.iter().enumerate() {
        for (j, d) in x.depths.iter().enumerate() {
            let f = |v: Option<f64>| v.map(|v| format!("{v:.3}")).unwrap_or_default();
            writeln!(w, "{i},{},{},{}", j + 1, f(d.0), f(d.1))?;
        }
    }

    // Annealing.
    let nt = res[0].anneal.len();
    let mut diff_lines = Vec::new();
    if nt > 0 {
        let mut w = create(cfg, "msd_anneal.csv")?;
        writeln!(w, "temperature_K,time_ps,msd_A2,msd_se,msd_single_origin_A2")?;
        let mut wd = create(cfg, "diffusion.csv")?;
        writeln!(wd, "temperature_K,D_cm2_per_s,D_se,N_tracked,N_that_jumped,N_desorbed,statistically_reliable")?;
        for t in 0..nt {
            let temp = res[0].anneal[t].temperature;
            for k in 0..res[0].anneal[t].msd.len() {
                let m = stat(&res.iter().map(|x| x.anneal[t].msd[k].1).collect::<Vec<_>>());
                let m0 = stat(&res.iter().map(|x| x.anneal[t].msd[k].2).collect::<Vec<_>>());
                writeln!(w, "{temp},{:.3},{:.5},{:.5},{:.5}", res[0].anneal[t].msd[k].0, m.0, m.1, m0.0)?;
            }
            let d = stat(&res.iter().map(|x| x.anneal[t].diffusivity_cm2s).collect::<Vec<_>>());
            let tracked: usize = res.iter().map(|x| x.anneal[t].n_start).sum();
            let jumped: usize = res.iter().map(|x| x.anneal[t].jumped).sum();
            let left: usize = res.iter().map(|x| x.anneal[t].left).sum();
            let reliable = res.iter().all(|x| x.anneal[t].reliable);
            writeln!(wd, "{temp},{:.4e},{:.4e},{tracked},{jumped},{left},{reliable}", d.0, d.1)?;
            diff_lines.push(format!(
                "  {temp:>6} K : D {} {:.2e} ± {:.1e} cm²/s   ({jumped} of {tracked} N moved > 1.5 Å, {left} left the surface){}",
                if reliable { "=" } else { "≲" },
                d.0,
                d.1,
                if reliable { "" } else { "  [not diffusive yet: upper bound only]" }
            ));
        }
    }

    // Summary.
    let ions = (cfg.ions * r) as f64;
    let total = |kind: &str| res.iter().flat_map(|x| &x.events).filter(|e| e.kind == kind).count() as f64;
    let energy = |kind: &str| res.iter().flat_map(|x| &x.events).filter(|e| e.kind == kind).map(|e| e.energy_ev).sum::<f64>();
    let final_state = |st: State| res.iter().map(|x| x.samples.last().expect("samples").count[st as usize]).sum::<f64>();
    let tl = final_state(State::TrappedLattice);
    let tv = final_state(State::TrappedVacancy);
    let df = final_state(State::Diffusing);
    let imp = tl + tv + df;
    let coef = |f: &dyn Fn(&ReplicaResult) -> f64| stat(&res.iter().map(|x| f(x) / cfg.ions as f64).collect::<Vec<_>>());
    let rn = coef(&|x| x.events.iter().filter(|e| e.kind == "reflected").count() as f64);
    let y = coef(&|x| x.events.iter().filter(|e| e.kind == "sputtered").count() as f64);
    let ri = coef(&|x| {
        let s = x.samples.last().expect("samples");
        [State::Diffusing, State::TrappedLattice, State::TrappedVacancy].iter().map(|&q| s.count[q as usize]).sum()
    });
    let range: Vec<f64> = res.iter().flat_map(|x| x.depths.iter().filter_map(|d| d.1)).collect();
    let fin: Vec<f64> = res.iter().flat_map(|x| x.depths.iter().filter_map(|d| d.0)).filter(|d| *d > crate::analysis::IMPLANT_DEPTH).collect();
    let moments = |v: &[f64]| {
        if v.is_empty() {
            return (0.0, 0.0, 0.0);
        }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        (m, s, v.iter().cloned().fold(0.0, f64::max))
    };
    let (rp, drp, rmax) = moments(&range);
    let (fp, dfp, fmax) = moments(&fin);
    let sp = total("sputtered");
    let by = |n: &str| res.iter().flat_map(|x| &x.events).filter(|e| e.kind == "sputtered" && NAMES[e.species as usize] == n).count();
    let safe = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };

    let mut t = String::new();
    t += "N implantation into 316L (Fe70 Cr18 Ni12) - summary\n";
    t += "====================================================\n";
    t += &format!("Ion energy {} eV, incidence {}°, substrate {} K, electronic stopping {}\n", cfg.energy_ev, cfg.angle_deg, cfg.temperature, if cfg.electronic { "on" } else { "off" });
    t += &format!("Slab {}x{}x{} fcc cells, {} metal atoms, a(T) = {:.4} Å, area {:.3e} cm²\n", cfg.cells[0], cfg.cells[1], cfg.cells[2], res[0].atoms, a0, area);
    t += &format!("{r} replicas x {} ions = {ions} ions; fluence per target {:.2e} ions/cm²\n", cfg.ions, cfg.ions as f64 / area);
    t += &format!("Simulated bombardment time per target: {:.1} ps; seed {}; wall time {:.0} s\n\n", cfg.ions as f64 * (cfg.cascade_fs + cfg.cool_fs) / 1000.0, cfg.seed, wall_s);
    t += "Final values (mean ± standard error over replicas)\n";
    t += &format!("  Implantation (retained fraction) : {:.3} ± {:.3}   ({imp} N atoms)\n", ri.0, ri.1);
    t += &format!("  Reflection coefficient R_N       : {:.3} ± {:.3}   ({} ions), mean energy {:.1} eV, energy reflection {:.4}\n", rn.0, rn.1, total("reflected"), safe(energy("reflected"), total("reflected")), energy("reflected") / (ions * cfg.energy_ev));
    t += &format!("  Sputtering yield Y (metal/ion)   : {:.3} ± {:.3}   ({sp} atoms: Fe {}, Cr {}, Ni {}), mean energy {:.1} eV\n", y.0, y.1, by("Fe"), by("Cr"), by("Ni"), safe(energy("sputtered"), sp));
    t += &format!("  Trapped N                        : {} ({:.1} % of implanted; at vacancies {tv}, other sites {tl})\n", tl + tv, 100.0 * safe(tl + tv, imp));
    t += &format!("  Diffusing (mobile) N             : {df} ({:.1} % of implanted)\n", 100.0 * safe(df, imp));
    t += &format!("  Adsorbed on surface / in flight  : {} / {}\n", final_state(State::Adsorbed), final_state(State::InFlight));
    t += &format!("  Re-emitted later / transmitted   : {} / {}\n", final_state(State::Desorbed), final_state(State::Transmitted));
    t += &format!("  N balance                        : {} accounted of {ions}\n", (0..crate::analysis::NSTATE).map(|k| res.iter().map(|x| x.samples.last().expect("s").count[k]).sum::<f64>()).sum::<f64>());
    let elec = res.iter().map(|x| x.samples.last().expect("s").e_electronic).sum::<f64>() / ions;
    t += &format!("  Electronic energy loss           : {:.1} eV per ion ({:.1} % of the ion energy, all moving atoms)\n", elec, 100.0 * elec / cfg.energy_ev);
    t += &format!("  Range after own cascade          : Rp = {:.2} Å, straggling {:.2} Å, max {:.2} Å ({} ions)\n", rp, drp, rmax, range.len());
    t += &format!("  Final depth of implanted N       : mean {:.2} Å, std {:.2} Å, max {:.2} Å ({} atoms)\n", fp, dfp, fmax, fin.len());
    if !diff_lines.is_empty() {
        t += &format!("\nN diffusion during annealing ({} ps per temperature)\n", cfg.anneal_ps);
        for l in &diff_lines {
            t += l;
            t += "\n";
        }
    }
    std::fs::write(format!("{}/summary.txt", cfg.out), &t)?;
    println!("\n{t}");
    Ok(())
}
