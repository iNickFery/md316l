//! Molecular dynamics of nitrogen ion implantation into 316L stainless steel.

mod analysis;
mod bulk;
mod calibrate;
mod config;
mod film;
mod impact;
mod implant;
mod movie;
mod output;
mod plot;
mod potential;
mod raster;
mod rng;
mod structure;
mod system;
mod units;
mod validate;

use config::Config;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn run(cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let start = std::time::Instant::now();
    let pot = potential::Potential::load(&cfg.potential, &potential::scaled_morse(cfg.morse_scale))?;
    std::fs::create_dir_all(&cfg.out)?;
    println!("Computing lattice constants ...");
    let a0 = structure::lattice_constant(&pot, cfg.temperature, cfg.seed);
    println!("  a({} K) = {a0:.4} Å", cfg.temperature);
    let scale: Vec<f64> = if cfg.anneal_ps > 0.0 {
        cfg.anneal_temps
            .iter()
            .map(|&t| structure::lattice_constant(&pot, t, cfg.seed) / a0)
            .collect()
    } else {
        vec![]
    };
    println!(
        "Bombardment: {} replicas x {} ions at {} eV, {} in parallel",
        cfg.replicas, cfg.ions, cfg.energy_ev, cfg.threads.min(cfg.replicas)
    );
    let next = AtomicUsize::new(0);
    let results = Mutex::new((0..cfg.replicas).map(|_| None).collect::<Vec<_>>());
    std::thread::scope(|scope| {
        for _ in 0..cfg.threads.min(cfg.replicas) {
            scope.spawn(|| loop {
                let r = next.fetch_add(1, Ordering::SeqCst);
                if r >= cfg.replicas {
                    break;
                }
                let out = implant::run_replica(cfg, &pot, a0, &scale, r);
                results.lock().expect("lock")[r] = Some(out);
            });
        }
    });
    let results = results
        .into_inner()?
        .into_iter()
        .map(|r| r.expect("replica finished"))
        .collect::<std::io::Result<Vec<_>>>()?;
    output::write_all(cfg, a0, &results, start.elapsed().as_secs_f64())?;
    plot::draw_all(&cfg.out)?;
    if cfg.movie {
        movie::render(&cfg.out)?;
    }
    println!("Results written to {}/", cfg.out);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print!("{}", config::HELP);
        return;
    };
    let result: Result<(), Box<dyn std::error::Error>> = (|| {
        if cmd == "help" || cmd == "--help" || cmd == "-h" {
            print!("{}", config::HELP);
            return Ok(());
        }
        let cfg = Config::parse(&args[1..])?;
        match cmd.as_str() {
            "run" => run(&cfg),
            "impact" => impact::run(&cfg),
            "check" => {
                let pot = potential::Potential::load(&cfg.potential, &potential::scaled_morse(cfg.morse_scale))?;
                if calibrate::check(&pot) {
                    Ok(())
                } else {
                    Err("self-test failed".into())
                }
            }
            "export" => {
                let pot = potential::Potential::load(&cfg.potential, &potential::DEFAULT_MORSE)?;
                Ok(calibrate::export(&pot, &cfg.out)?)
            }
            "plot" => plot::draw_all(&cfg.out),
            "validate" => validate::run(&cfg.out),
            "diffusion" => bulk::run(&cfg),
            "view" => movie::render(&cfg.out),
            "stills" => movie::Movie::load(&format!("{}/movie.bin", cfg.out))
                .and_then(|m| film::stills(&m, &cfg.out, &[0.0, 0.07, 0.12, 0.3, 0.6, 0.999])),
            other => Err(format!("unknown command '{other}'\n\n{}", config::HELP).into()),
        }
    })();
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
