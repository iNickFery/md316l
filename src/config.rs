//! Run parameters and command-line parsing.

#[derive(Clone, Debug)]
pub struct Config {
    pub potential: String,
    pub out: String,
    pub ions: usize,
    pub replicas: usize,
    pub threads: usize,
    pub energy_ev: f64,
    pub angle_deg: f64,
    pub temperature: f64,
    pub cells: [usize; 3],
    pub equil_fs: f64,
    pub cascade_fs: f64,
    pub cool_fs: f64,
    pub sample_fs: f64,
    pub dt_max: f64,
    pub dx_max: f64,
    pub electronic: bool,
    /// Record the first target for the 3-D viewer and the animation.
    pub movie: bool,
    pub anneal_ps: f64,
    pub anneal_temps: Vec<f64>,
    pub seed: u64,
    /// Multiplier of the N–metal Morse well depth (sensitivity study).
    pub morse_scale: f64,
    /// Multiplier of the electronic stopping cross section (sensitivity study).
    pub stop_scale: f64,
    /// Number of independently prepared target slabs for the `impact` command.
    pub bases: usize,
    /// Temperatures (K) and length (ps) of the bulk diffusion runs.
    pub diff_temps: Vec<f64>,
    pub diff_ps: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            potential: "potentials/FeNiCr_Zhou2018.eam.alloy".into(),
            out: "results".into(),
            ions: 120,
            replicas: 4,
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            energy_ev: 500.0,
            angle_deg: 7.0,
            temperature: 300.0,
            cells: [10, 10, 14],
            equil_fs: 3000.0,
            cascade_fs: 800.0,
            cool_fs: 400.0,
            sample_fs: 50.0,
            dt_max: 2.0,
            dx_max: 0.05,
            electronic: true,
            movie: true,
            anneal_ps: 20.0,
            anneal_temps: vec![900.0, 1200.0, 1500.0],
            seed: 2026,
            morse_scale: 1.0,
            stop_scale: 1.0,
            bases: 4,
            diff_temps: vec![1600.0, 1750.0, 1900.0, 2050.0],
            diff_ps: 1000.0,
        }
    }
}

pub const HELP: &str = "\
md316l - MD simulation of nitrogen implantation into 316L stainless steel (Fe70 Cr18 Ni12)

USAGE:
    md316l run   [options]     run the simulation, write CSV files and plots
    md316l impact [options]    independent single impacts on pristine surfaces (--ions = total)
    md316l check [options]     physics and numerics self-test
    md316l export --out DIR    write test data for the cross-check against LAMMPS
    md316l diffusion [options] bulk N diffusion coefficients and Arrhenius fit
    md316l validate --out DIR  compare single-impact runs in DIR with the reference data
    md316l plot  --out DIR     redraw the plots from existing CSV files
    md316l view  --out DIR     rebuild viewer.html, movie.gif and movie.mp4 from movie.bin
    md316l stills --out DIR    write a few single pictures of the video as PNG

OPTIONS (defaults in brackets):
    --energy EV          ion kinetic energy [500]
    --angle DEG          incidence angle from the surface normal [7]
    --ions N             ions per replica [120]
    --replicas N         independent targets, for statistics [4]
    --threads N          replicas simulated in parallel [all cores]
    --temp K             substrate temperature [300]
    --cells NX NY NZ     slab size in fcc unit cells [10 10 14]
    --cascade-fs T       collision phase per ion, bath thermostat only [800]
    --cool-fs T          cooling phase per ion, whole-slab thermostat [400]
    --sample-fs T        sampling interval [50]
    --anneal-ps T        annealing time per temperature, 0 = skip [20]
    --anneal-temps LIST  comma separated temperatures in K [900,1200,1500]
    --no-electronic      switch off electronic stopping
    --no-movie           do not create the viewer and the animations
    --seed S             random seed [2026]
    --dt-max FS          largest time step [2.0]
    --dx-max A           largest displacement per step [0.05]
    --morse-scale F      scale the N-metal well depth (sensitivity study) [1]
    --stop-scale F       scale electronic stopping (sensitivity study) [1]
    --bases N            prepared slabs used by 'impact' [4]
    --diff-temps LIST    temperatures of 'diffusion' in K [1600,1750,1900,2050]
    --diff-ps T          length of each 'diffusion' run [1000]
    --potential FILE     EAM eam/alloy file [potentials/FeNiCr_Zhou2018.eam.alloy]
    --out DIR            output directory [results]
";

impl Config {
    pub fn parse(args: &[String]) -> Result<Config, String> {
        let mut c = Config::default();
        let mut it = args.iter();
        fn val<T: std::str::FromStr>(it: &mut std::slice::Iter<String>, key: &str) -> Result<T, String> {
            it.next()
                .ok_or_else(|| format!("{key} needs a value"))?
                .parse()
                .map_err(|_| format!("bad value for {key}"))
        }
        while let Some(k) = it.next() {
            let key = k.as_str();
            match key {
                "--energy" => c.energy_ev = val(&mut it, key)?,
                "--angle" => c.angle_deg = val(&mut it, key)?,
                "--ions" => c.ions = val(&mut it, key)?,
                "--replicas" => c.replicas = val(&mut it, key)?,
                "--threads" => c.threads = val(&mut it, key)?,
                "--temp" => c.temperature = val(&mut it, key)?,
                "--cells" => {
                    for i in 0..3 {
                        c.cells[i] = val(&mut it, key)?;
                    }
                }
                "--cascade-fs" => c.cascade_fs = val(&mut it, key)?,
                "--cool-fs" => c.cool_fs = val(&mut it, key)?,
                "--sample-fs" => c.sample_fs = val(&mut it, key)?,
                "--equil-fs" => c.equil_fs = val(&mut it, key)?,
                "--anneal-ps" => c.anneal_ps = val(&mut it, key)?,
                "--anneal-temps" => {
                    let s: String = val(&mut it, key)?;
                    c.anneal_temps = s
                        .split(',')
                        .map(|x| x.trim().parse().map_err(|_| "bad temperature list".to_string()))
                        .collect::<Result<_, _>>()?;
                }
                "--no-electronic" => c.electronic = false,
                "--no-movie" => c.movie = false,
                "--seed" => c.seed = val(&mut it, key)?,
                "--dt-max" => c.dt_max = val(&mut it, key)?,
                "--dx-max" => c.dx_max = val(&mut it, key)?,
                "--morse-scale" => c.morse_scale = val(&mut it, key)?,
                "--stop-scale" => c.stop_scale = val(&mut it, key)?,
                "--bases" => c.bases = val(&mut it, key)?,
                "--diff-ps" => c.diff_ps = val(&mut it, key)?,
                "--diff-temps" => {
                    let s: String = val(&mut it, key)?;
                    c.diff_temps = s
                        .split(',')
                        .map(|x| x.trim().parse().map_err(|_| format!("bad temperature '{x}'")))
                        .collect::<Result<_, _>>()?;
                }
                "--potential" => c.potential = val(&mut it, key)?,
                "--out" => c.out = val(&mut it, key)?,
                _ => return Err(format!("unknown option {key}")),
            }
        }
        if c.ions == 0 || c.replicas == 0 || c.threads == 0 || c.bases == 0 {
            return Err("--ions, --replicas, --threads and --bases must be positive".into());
        }
        if !(c.dt_max > 0.0 && c.dx_max > 0.0 && c.morse_scale >= 0.0 && c.stop_scale >= 0.0) {
            return Err("step limits and scale factors must be positive".into());
        }
        if c.cells[0] < 4 || c.cells[1] < 4 || c.cells[2] < 6 {
            return Err("--cells must be at least 4 4 6".into());
        }
        if !(c.energy_ev > 0.0 && c.sample_fs > 0.0 && c.cascade_fs > 0.0 && c.cool_fs >= 0.0) {
            return Err("energy and time settings must be positive".into());
        }
        let window = c.cascade_fs + c.cool_fs;
        if (window / c.sample_fs - (window / c.sample_fs).round()).abs() > 1e-9 {
            return Err("cascade-fs + cool-fs must be a multiple of sample-fs".into());
        }
        Ok(c)
    }
}
