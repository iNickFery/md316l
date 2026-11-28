//! PNG plots drawn from the CSV files of a finished run.

use plotters::prelude::*;
use plotters::style::{register_font, FontStyle};
use std::collections::HashMap;

type Res = Result<(), Box<dyn std::error::Error>>;

struct Table(HashMap<String, Vec<f64>>);

impl Table {
    fn read(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut lines = text.lines();
        let head: Vec<&str> = lines.next().ok_or("empty CSV")?.split(',').collect();
        let mut cols = vec![Vec::new(); head.len()];
        for l in lines {
            for (k, v) in l.split(',').enumerate() {
                cols[k].push(v.parse().unwrap_or(f64::NAN));
            }
        }
        Ok(Table(head.iter().map(|s| s.to_string()).zip(cols).collect()))
    }
    fn col(&self, name: &str) -> &[f64] {
        self.0.get(name).map(Vec::as_slice).unwrap_or(&[])
    }
}

const BLUE_: RGBColor = RGBColor(0, 114, 178);
const ORANGE: RGBColor = RGBColor(213, 94, 0);
const GREEN_: RGBColor = RGBColor(0, 158, 115);
const PURPLE: RGBColor = RGBColor(204, 121, 167);
const GREY: RGBColor = RGBColor(90, 90, 90);

struct Series<'a> {
    label: &'a str,
    x: &'a [f64],
    y: &'a [f64],
    /// Standard error, drawn as a shaded band.
    se: Option<&'a [f64]>,
    color: RGBColor,
}

fn panel(
    area: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    title: &str,
    xlab: &str,
    ylab: &str,
    series: &[Series],
) -> Res {
    let xmax = series.iter().flat_map(|s| s.x).cloned().fold(0.0, f64::max).max(1e-9);
    let mut ymax: f64 = 0.0;
    for s in series {
        for (i, &y) in s.y.iter().enumerate() {
            ymax = ymax.max(y + s.se.map(|e| e[i]).unwrap_or(0.0));
        }
    }
    let ymax = if ymax > 0.0 { ymax * if series.len() >= 4 { 1.6 } else { 1.28 } } else { 1.0 };
    let mut c = ChartBuilder::on(area)
        .caption(title, ("sans-serif", 26))
        .margin(14)
        .x_label_area_size(52)
        .y_label_area_size(78)
        .build_cartesian_2d(0.0..xmax, 0.0..ymax)?;
    c.configure_mesh()
        .x_desc(xlab)
        .y_desc(ylab)
        .label_style(("sans-serif", 18))
        .axis_desc_style(("sans-serif", 20))
        .light_line_style(WHITE)
        .bold_line_style(RGBColor(225, 225, 225))
        .draw()?;
    for s in series {
        let color = s.color;
        if let Some(se) = s.se {
            let mut band: Vec<(f64, f64)> = s.x.iter().zip(s.y).zip(se).map(|((&x, &y), &e)| (x, y + e)).collect();
            band.extend(s.x.iter().zip(s.y).zip(se).rev().map(|((&x, &y), &e)| (x, (y - e).max(0.0))));
            c.draw_series(std::iter::once(Polygon::new(band, color.mix(0.18))))?;
        }
        c.draw_series(LineSeries::new(s.x.iter().cloned().zip(s.y.iter().cloned()), color.stroke_width(if s.label.contains("every sample") { 1 } else { 2 })))?
            .label(s.label)
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 24, y)], color.stroke_width(3)));
    }
    c.configure_series_labels()
        .position(SeriesLabelPosition::UpperLeft)
        .label_font(("sans-serif", 18))
        .background_style(WHITE.mix(0.85))
        .border_style(RGBColor(200, 200, 200))
        .draw()?;
    Ok(())
}

/// Figure made of vertically stacked panels.
fn figure(path: &str, panels: &[(&str, &str, &str, Vec<Series>)]) -> Res {
    let root = BitMapBackend::new(path, (1400, 520 * panels.len() as u32)).into_drawing_area();
    root.fill(&WHITE)?;
    let areas = root.split_evenly((panels.len(), 1));
    for (a, p) in areas.iter().zip(panels) {
        panel(a, p.0, p.1, p.2, &p.3)?;
    }
    root.present()?;
    Ok(())
}

fn s<'a>(label: &'a str, x: &'a [f64], y: &'a [f64], color: RGBColor) -> Series<'a> {
    Series { label, x, y, se: None, color }
}
fn sb<'a>(label: &'a str, x: &'a [f64], y: &'a [f64], se: &'a [f64], color: RGBColor) -> Series<'a> {
    Series { label, x, y, se: Some(se), color }
}

/// Centred running mean over `w` samples.
fn smooth(y: &[f64], w: usize) -> Vec<f64> {
    (0..y.len())
        .map(|i| {
            let a = i.saturating_sub(w / 2);
            let b = (i + w / 2 + 1).min(y.len());
            y[a..b].iter().sum::<f64>() / (b - a) as f64
        })
        .collect()
}

pub fn draw_all(dir: &str) -> Res {
    register_font("sans-serif", FontStyle::Normal, include_bytes!("../assets/DejaVuSans.ttf"))
        .map_err(|_| "cannot load the embedded font")?;
    let ts = Table::read(&format!("{dir}/timeseries.csv"))?;
    let t = ts.col("time_ps");
    let xl = "Bombardment time (ps)";
    let p = |n: &str| format!("{dir}/{n}");
    // Samples per ion, used to average out the oscillation within one impact window.
    let per_ion = ts.col("ions").iter().filter(|&&n| n == 1.0).count().max(1);
    let diffusing_avg = smooth(ts.col("diffusing"), 4 * per_ion);
    // State at the end of every impact window, i.e. after the cascade has cooled down.
    let cooled = |name: &str| -> Vec<f64> { ts.col(name).iter().step_by(per_ion).cloned().collect() };
    let tq = cooled("time_ps");
    let (trapped_q, trapped_se_q) = (cooled("trapped"), cooled("trapped_se"));
    let (vac_site_q, lat_site_q) = (cooled("trapped_vacancy"), cooled("trapped_lattice"));
    let frac_q = cooled("trap_fraction");
    let (vac_q, int_q) = (cooled("vacancies"), cooled("interstitials"));
    let depth_q = cooled("mean_depth_A");

    figure(&p("1_implantation.png"), &[
        ("Implantation: N retained below the surface", xl, "N atoms per target", vec![
            sb("implanted N (band: standard error)", t, ts.col("implanted"), ts.col("implanted_se"), BLUE_),
            s("ions launched", t, ts.col("ions"), GREY),
        ]),
        ("Retained fraction", xl, "implanted / launched", vec![s("implantation fraction", t, ts.col("implant_fraction"), BLUE_)]),
        ("Mean depth of implanted N", xl, "depth (Å)", vec![s("mean depth", &tq, &depth_q, ORANGE)]),
    ])?;
    figure(&p("2_trapping.png"), &[
        ("Trapping (after each cascade has cooled)", xl, "N atoms per target", vec![
            sb("trapped (total)", &tq, &trapped_q, &trapped_se_q, BLUE_),
            s("trapped at a vacancy", &tq, &vac_site_q, ORANGE),
            s("trapped at other sites", &tq, &lat_site_q, GREEN_),
        ]),
        ("Trapped fraction of implanted N", xl, "fraction", vec![s("trapped / implanted", &tq, &frac_q, BLUE_)]),
        ("Point defects after cooling (Wigner-Seitz)", xl, "count per target", vec![
            s("vacancies", &tq, &vac_q, PURPLE),
            s("metal interstitials", &tq, &int_q, GREEN_),
        ]),
    ])?;
    let mut panels = vec![
        ("Diffusion: mobile (non-trapped) implanted N", xl, "N atoms per target", vec![
            s("diffusing N (every sample)", t, ts.col("diffusing"), RGBColor(240, 190, 150)),
            s("running mean over 4 ion impacts", t, &diffusing_avg, ORANGE),
        ]),
        ("Displacement of implanted N since the end of its ballistic phase", xl, "MSD (Å²)", vec![
            s("mean square displacement", t, ts.col("msd_A2"), BLUE_),
        ]),
    ];
    let msd = Table::read(&p("msd_anneal.csv")).ok();
    let mut curves: Vec<(String, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    if let Some(m) = &msd {
        let (temp, time, val, se) = (m.col("temperature_K"), m.col("time_ps"), m.col("msd_A2"), m.col("msd_se"));
        for i in 0..temp.len() {
            let name = format!("{} K", temp[i]);
            if curves.last().map(|c| c.0 != name).unwrap_or(true) {
                curves.push((name, vec![], vec![], vec![]));
            }
            // Long lags have few time origins; show the first half only.
            let c = curves.last_mut().expect("curve");
            c.1.push(time[i]);
            c.2.push(val[i]);
            c.3.push(se[i]);
        }
        for c in &mut curves {
            let half = c.1.len() / 2 + 1;
            c.1.truncate(half);
            c.2.truncate(half);
            c.3.truncate(half);
        }
        let colors = [BLUE_, ORANGE, PURPLE, GREEN_, GREY];
        panels.push((
            "N mean square displacement during annealing",
            "Lag time (ps)",
            "MSD (Å²)",
            curves.iter().enumerate().map(|(i, c)| sb(&c.0, &c.1, &c.2, &c.3, colors[i % 5])).collect(),
        ));
    }
    figure(&p("3_diffusion.png"), &panels)?;
    figure(&p("4_sputtering.png"), &[
        ("Sputtering: cumulative sputtered metal atoms", xl, "atoms per target", vec![
            sb("total", t, ts.col("sputtered"), ts.col("sputtered_se"), GREY),
            s("Fe", t, ts.col("sput_Fe"), BLUE_),
            s("Cr", t, ts.col("sput_Cr"), ORANGE),
            s("Ni", t, ts.col("sput_Ni"), GREEN_),
        ]),
        ("Sputtering yield (running value)", xl, "atoms per ion", vec![s("Y(t)", t, ts.col("sputter_yield"), GREY)]),
    ])?;
    figure(&p("5_reflection.png"), &[
        ("Reflection: cumulative backscattered N", xl, "N atoms per target", vec![
            sb("reflected", t, ts.col("reflected"), ts.col("reflected_se"), PURPLE),
            s("re-emitted later", t, ts.col("desorbed"), GREEN_),
            s("on the surface", t, ts.col("adsorbed"), ORANGE),
        ]),
        ("Reflection coefficient (running value)", xl, "reflected / launched", vec![s("R(t)", t, ts.col("reflection_coeff"), PURPLE)]),
    ])?;
    figure(&p("0_overview.png"), &[(
        "Nitrogen implantation into 316L: all processes vs time", xl, "atoms per target", vec![
            s("implanted", t, ts.col("implanted"), BLUE_),
            s("trapped (cooled)", &tq, &trapped_q, GREEN_),
            s("diffusing (running mean)", t, &diffusing_avg, ORANGE),
            s("sputtered metal", t, ts.col("sputtered"), GREY),
            s("reflected", t, ts.col("reflected"), PURPLE),
        ],
    )])?;

    let one = Table::read(&p("single_ion.csv"))?;
    let tau = one.col("time_after_impact_ps");
    figure(&p("6_single_ion_kinetics.png"), &[
        ("Fate of one ion vs time after impact (average over all ions)", "Time after impact (ps)", "probability", vec![
            s("implanted", tau, one.col("P_implanted"), BLUE_),
            s("trapped", tau, one.col("P_trapped"), GREEN_),
            s("diffusing", tau, one.col("P_diffusing"), ORANGE),
            s("reflected", tau, one.col("P_reflected"), PURPLE),
            s("on the surface", tau, one.col("P_adsorbed"), GREY),
        ]),
        ("Sputtered metal atoms per ion", "Time after impact (ps)", "atoms per ion", vec![s("sputtered", tau, one.col("sputtered_per_ion"), GREY)]),
        ("Mean kinetic energy of the ion still in the target", "Time after impact (ps)", "energy (eV)", vec![s("N energy", tau, one.col("mean_ion_energy_eV"), ORANGE)]),
    ])?;
    depth_histogram(&p("depths.csv"), &p("7_depth_profile.png"))?;
    Ok(())
}

fn depth_histogram(csv: &str, png: &str) -> Res {
    let d = Table::read(csv)?;
    const BIN: f64 = 2.0;
    let hist = |v: &[f64]| {
        let v: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite() && *x > 0.9).collect();
        let n = v.iter().cloned().fold(20.0, f64::max);
        let mut h = vec![0.0; (n / BIN) as usize + 2];
        for x in &v {
            h[(x / BIN) as usize] += 1.0 / (v.len() as f64 * BIN);
        }
        h
    };
    let a = hist(d.col("depth_after_own_cascade_A"));
    let b = hist(d.col("final_depth_A"));
    let n = a.len().max(b.len());
    let x: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * BIN).collect();
    let pad = |mut v: Vec<f64>| {
        v.resize(n, 0.0);
        v
    };
    let (a, b) = (pad(a), pad(b));
    figure(png, &[("Depth profile of implanted N", "Depth below surface (Å)", "probability density (1/Å)", vec![
        s("after own cascade (primary range)", &x, &a, BLUE_),
        s("end of bombardment", &x, &b, ORANGE),
    ])])
}
