//! `md316l validate`: collects the single-impact runs found in a directory and compares them
//! with the binary-collision reference data (RustBCA, see `tools/rustbca_benchmark.py`).
//!
//! Expected layout: `DIR/<run>/summary.csv` and `impacts.csv`, `DIR/bca.csv`, `DIR/bca_depths.csv`.

use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::{register_font, FontStyle};
use std::collections::HashMap;
use std::fmt::Write as _;

type Res = Result<(), Box<dyn std::error::Error>>;
type Row = HashMap<String, String>;

const MD: RGBColor = RGBColor(20, 20, 20);
const ZBL: RGBColor = RGBColor(0, 114, 178);
const KRC: RGBColor = RGBColor(213, 94, 0);
const BIN: f64 = 2.0;

fn rows(path: &str) -> Result<Vec<Row>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().ok_or("empty CSV")?.split(',').collect();
    Ok(lines
        .map(|l| head.iter().zip(l.split(',')).map(|(h, v)| (h.to_string(), v.to_string())).collect())
        .collect())
}

fn num(r: &Row, key: &str) -> f64 {
    r.get(key).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN)
}

/// Quantities compared: (title, MD value column, MD error column, BCA column).
const QUANTITIES: [(&str, &str, &str, &str); 4] = [
    ("Reflection coefficient R", "R", "R_se", "R"),
    ("Sputtering yield Y (atoms/ion)", "Y", "Y_se", "Y"),
    ("Mean depth of retained N, Rp (Å)", "Rp_A", "Rp_se", "Rp"),
    ("Energy reflection coefficient", "RE", "RE_se", "RE"),
];

const VARIANTS: [(&str, &str); 8] = [
    ("E500", "reference run"),
    ("conv_dt", "time step limits halved"),
    ("conv_window", "run time doubled (1.6 ps)"),
    ("conv_size", "target 12×12×16 cells"),
    ("sens_morse070", "N–metal well depth −30 %"),
    ("sens_morse130", "N–metal well depth +30 %"),
    ("sens_stop070", "electronic stopping −30 %"),
    ("sens_stop130", "electronic stopping +30 %"),
];

/// Draws a figure twice: as a vector graphic (SVG) and as a PNG at twice that size.
macro_rules! both {
    ($stem:expr, ($w:expr, $h:expr), $draw:ident, $($arg:expr),*) => {{
        let svg = format!("{}.svg", $stem);
        $draw(SVGBackend::new(&svg, ($w, $h)).into_drawing_area(), 1, $($arg),*)?;
        let png = format!("{}.png", $stem);
        $draw(BitMapBackend::new(&png, (2 * $w, 2 * $h)).into_drawing_area(), 2, $($arg),*)?;
    }};
}
pub(crate) use both;

fn energy_figure<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, k: u32, md: &[&Row], bca: &[Row]) -> Res
where
    DB::ErrorType: 'static,
{
    let ki = k as i32;
    root.fill(&WHITE)?;
    let root = root.margin(16 * ki, 0, 0, 0).titled("N⁺ on Fe70Cr18Ni12, 7° incidence: molecular dynamics and binary-collision reference", ("sans-serif", 38 * k))?;
    let areas = root.split_evenly((2, 2));
    for (area, (title, col, err, bcol)) in areas.iter().zip(QUANTITIES) {
        let mut ymax: f64 = 0.0;
        for r in md {
            ymax = ymax.max(num(r, col) + 2.0 * num(r, err));
        }
        for r in bca.iter().filter(|r| num(r, "E") <= 750.0) {
            ymax = ymax.max(num(r, bcol));
        }
        let mut c = ChartBuilder::on(area)
            .caption(title, ("sans-serif", 30 * k))
            .margin(24 * k)
            .x_label_area_size(62 * k)
            .y_label_area_size(90 * k)
            .build_cartesian_2d(0.0..780.0, 0.0..ymax * 1.18)?;
        c.configure_mesh()
            .x_desc("ion energy (eV)")
            .x_label_formatter(&|v| format!("{v:.0}"))
            .label_style(("sans-serif", 24 * k))
            .axis_desc_style(("sans-serif", 26 * k))
            .light_line_style(WHITE)
            .bold_line_style(RGBColor(226, 226, 226))
            .draw()?;
        for (name, label, color) in [("ZBL", "BCA (RustBCA), ZBL", ZBL), ("KR_C", "BCA (RustBCA), Kr–C", KRC)] {
            let line: Vec<(f64, f64)> = bca
                .iter()
                .filter(|r| r.get("potential").is_some_and(|p| p == name) && num(r, "E") <= 750.0)
                .map(|r| (num(r, "E"), num(r, bcol)))
                .collect();
            c.draw_series(LineSeries::new(line, color.stroke_width(4 * k)))?
                .label(label)
                .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 34 * ki, y)], color.stroke_width(4 * k)));
        }
        c.draw_series(md.iter().map(|r| {
            let (e, v, s) = (num(r, "energy_eV"), num(r, col), num(r, err));
            ErrorBar::new_vertical(e, (v - 1.96 * s).max(0.0), v, v + 1.96 * s, MD.stroke_width(3 * k), 16 * k)
        }))?;
        c.draw_series(md.iter().map(|r| Circle::new((num(r, "energy_eV"), num(r, col)), 9 * ki, MD.filled())))?
            .label("MD, this work (95 % CI)")
            .legend(|(x, y)| Circle::new((x + 17 * ki, y), 9 * ki, MD.filled()));
        let position = if col == "R" || col == "RE" { SeriesLabelPosition::UpperRight } else { SeriesLabelPosition::LowerRight };
        c.configure_series_labels()
            .position(position)
            .label_font(("sans-serif", 24 * k))
            .legend_area_size(46 * k)
            .margin(14 * k)
            .background_style(WHITE.mix(0.9))
            .border_style(RGBColor(190, 190, 190))
            .draw()?;
    }
    root.present()?;
    Ok(())
}

fn convergence_figure<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, k: u32, runs: &[(&str, &Row)]) -> Res
where
    DB::ErrorType: 'static,
{
    let (ki, kf) = (k as i32, k as f64);
    root.fill(&WHITE)?;
    let root = root.margin(16 * ki, 0, 0, 0).titled("500 eV: numerical convergence and sensitivity to model parameters (95 % CI)", ("sans-serif", 36 * k))?;
    let (names, panels) = root.split_horizontally(480 * ki);
    let areas = panels.split_evenly((1, 3));
    let n = runs.len() as f64;
    let reference = runs[0].1;
    for (area, (title, col, err, _)) in areas.iter().zip(QUANTITIES) {
        let lo = runs.iter().map(|(_, r)| num(r, col) - 2.5 * num(r, err)).fold(f64::INFINITY, f64::min);
        let hi = runs.iter().map(|(_, r)| num(r, col) + 2.5 * num(r, err)).fold(f64::NEG_INFINITY, f64::max);
        let mut c = ChartBuilder::on(area)
            .caption(title.replace("Mean depth of retained N, ", "").replace(" (atoms/ion)", ""), ("sans-serif", 30 * k))
            .margin(20 * k)
            .x_label_area_size(48 * k)
            .build_cartesian_2d(lo..hi, 0.0..n)?;
        c.configure_mesh()
            .disable_y_mesh()
            .y_labels(0)
            .x_labels(5)
            .label_style(("sans-serif", 24 * k))
            .light_line_style(WHITE)
            .bold_line_style(RGBColor(228, 228, 228))
            .draw()?;
        // Band of the reference run.
        let (v, s) = (num(reference, col), num(reference, err));
        c.draw_series(std::iter::once(Rectangle::new([(v - 1.96 * s, 0.0), (v + 1.96 * s, n)], ZBL.mix(0.10).filled())))?;
        c.draw_series(std::iter::once(PathElement::new(vec![(v, 0.0), (v, n)], ZBL.mix(0.6).stroke_width(2 * k))))?;
        c.draw_series(runs.iter().enumerate().map(|(i, (_, r))| {
            let (v, s, y) = (num(r, col), num(r, err), n - i as f64 - 0.5);
            ErrorBar::new_horizontal(y, v - 1.96 * s, v, v + 1.96 * s, MD.stroke_width(3 * k), 14 * k)
        }))?;
        c.draw_series(runs.iter().enumerate().map(|(i, (_, r))| Circle::new((num(r, col), n - i as f64 - 0.5), 8 * ki, MD.filled())))?;
    }
    // Row names, aligned with the plotting areas (title and margins above, axis labels below).
    let (_, height) = names.dim_in_pixel();
    let (top, bottom) = (62.0 * kf, height as f64 - 68.0 * kf);
    for (i, (label, _)) in runs.iter().enumerate() {
        let y = top + (bottom - top) * (i as f64 + 0.5) / n;
        names.draw(&Text::new(label.to_string(), (30 * ki, y as i32 - 14 * ki), ("sans-serif", 27 * k).into_font()))?;
    }
    root.present()?;
    Ok(())
}

fn depth_figure<DB: DrawingBackend>(root: DrawingArea<DB, Shift>, k: u32, impacts: &[Row], profiles: &[Row]) -> Res
where
    DB::ErrorType: 'static,
{
    let ki = k as i32;
    let depths: Vec<f64> = impacts
        .iter()
        .filter(|r| r.get("fate").is_some_and(|f| f == "implanted"))
        .map(|r| num(r, "depth_A"))
        .collect();
    let ions = impacts.len() as f64;
    let mut hist = [0.0f64; 25];
    for d in &depths {
        hist[((d.max(0.0) / BIN) as usize).min(24)] += 1.0 / ions;
    }
    let bca = |name: &str| -> Vec<(f64, f64)> {
        profiles
            .iter()
            .filter(|r| r.get("potential").is_some_and(|p| p == name) && num(r, "E_eV") == 500.0 && num(r, "depth_low_A") < 50.0)
            .map(|r| (num(r, "depth_low_A") + 0.5 * BIN, num(r, "fraction_of_ions")))
            .collect()
    };
    let ymax = hist.iter().cloned().chain(bca("ZBL").iter().map(|p| p.1)).chain(bca("KR_C").iter().map(|p| p.1)).fold(0.0, f64::max);
    root.fill(&WHITE)?;
    let mut c = ChartBuilder::on(&root)
        .caption("Depth distribution of retained N, 500 eV", ("sans-serif", 36 * k))
        .margin(28 * k)
        .x_label_area_size(66 * k)
        .y_label_area_size(100 * k)
        .build_cartesian_2d(0.0..50.0, 0.0..ymax * 1.15)?;
    c.configure_mesh()
        .x_desc("depth (Å)")
        .y_desc("fraction of incident ions per 2 Å")
        .label_style(("sans-serif", 24 * k))
        .axis_desc_style(("sans-serif", 28 * k))
        .light_line_style(WHITE)
        .bold_line_style(RGBColor(226, 226, 226))
        .draw()?;
    let grey = RGBColor(120, 120, 120);
    c.draw_series(hist.iter().enumerate().map(|(i, &h)| {
        Rectangle::new([(i as f64 * BIN + 0.08, 0.0), ((i + 1) as f64 * BIN - 0.08, h)], grey.mix(0.55).filled())
    }))?
    .label("MD, this work (crystalline target)")
    .legend(move |(x, y)| Rectangle::new([(x, y - 9 * ki), (x + 34 * ki, y + 9 * ki)], grey.mix(0.55).filled()));
    for (name, label, color) in [("ZBL", "BCA, ZBL (amorphous target)", ZBL), ("KR_C", "BCA, Kr–C (amorphous target)", KRC)] {
        c.draw_series(LineSeries::new(bca(name), color.stroke_width(4 * k)))?
            .label(label)
            .legend(move |(x, y)| PathElement::new(vec![(x, y), (x + 34 * ki, y)], color.stroke_width(4 * k)));
    }
    c.configure_series_labels()
        .position(SeriesLabelPosition::UpperRight)
        .label_font(("sans-serif", 26 * k))
        .legend_area_size(46 * k)
        .margin(18 * k)
        .border_style(RGBColor(190, 190, 190))
        .draw()?;
    root.present()?;
    Ok(())
}

pub fn run(dir: &str) -> Res {
    register_font("sans-serif", FontStyle::Normal, include_bytes!("../assets/DejaVuSans.ttf"))
        .map_err(|_| "cannot load the embedded font")?;
    let bca = rows(&format!("{dir}/bca.csv"))?;
    let profiles = rows(&format!("{dir}/bca_depths.csv"))?;
    let mut summaries: HashMap<String, Row> = HashMap::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let file = path.join("summary.csv");
        if let (Some(name), true) = (path.file_name().and_then(|n| n.to_str()), file.is_file()) {
            if let Some(r) = rows(&file.to_string_lossy())?.into_iter().next() {
                summaries.insert(name.to_string(), r);
            }
        }
    }
    let mut energies: Vec<&Row> =
        summaries.iter().filter(|(n, _)| n.starts_with('E')).map(|(_, r)| r).collect();
    energies.sort_by(|a, b| num(a, "energy_eV").total_cmp(&num(b, "energy_eV")));
    if energies.is_empty() {
        return Err(format!("no runs found in {dir}").into());
    }
    both!(format!("{dir}/validation_energy"), (2000, 1500), energy_figure, &energies, &bca);

    let mut md = String::from("# Single impacts on pristine surfaces: MD against RustBCA\n\n");
    md.push_str("Uncertainties are one standard error. BCA: 100 000 ions per point.\n\n");
    md.push_str("| E (eV) | ions | R MD | R BCA ZBL / Kr–C | Y MD | Y BCA ZBL / Kr–C | Rp MD (Å) | Rp BCA ZBL / Kr–C | RE MD | RE BCA ZBL / Kr–C |\n");
    md.push_str("|---|---|---|---|---|---|---|---|---|---|\n");
    for r in &energies {
        let e = num(r, "energy_eV");
        let b = |name: &str, col: &str| -> f64 {
            bca.iter()
                .find(|x| x.get("potential").is_some_and(|p| p == name) && num(x, "E") == e)
                .map(|x| num(x, col))
                .unwrap_or(f64::NAN)
        };
        let _ = writeln!(
            md,
            "| {e:.0} | {:.0} | {:.3} ± {:.3} | {:.3} / {:.3} | {:.2} ± {:.2} | {:.2} / {:.2} | {:.1} ± {:.1} | {:.1} / {:.1} | {:.3} ± {:.3} | {:.3} / {:.3} |",
            num(r, "ions"), num(r, "R"), num(r, "R_se"), b("ZBL", "R"), b("KR_C", "R"),
            num(r, "Y"), num(r, "Y_se"), b("ZBL", "Y"), b("KR_C", "Y"),
            num(r, "Rp_A"), num(r, "Rp_se"), b("ZBL", "Rp"), b("KR_C", "Rp"),
            num(r, "RE"), num(r, "RE_se"), b("ZBL", "RE"), b("KR_C", "RE")
        );
    }

    let runs: Vec<(&str, &Row)> =
        VARIANTS.iter().filter_map(|(key, label)| summaries.get(*key).map(|r| (*label, r))).collect();
    if summaries.contains_key("E500") {
        both!(format!("{dir}/validation_convergence"), (2100, 820), convergence_figure, &runs);
        let impacts = rows(&format!("{dir}/E500/impacts.csv"))?;
        both!(format!("{dir}/validation_depth"), (1600, 900), depth_figure, &impacts, &profiles);
        md.push_str("\n## 500 eV: convergence and sensitivity\n\n");
        md.push_str("z = difference from the reference run divided by the combined standard error; |z| < 2 means no significant change.\n\n");
        md.push_str("| run | ions | R | z | Y | z | Rp (Å) | z |\n|---|---|---|---|---|---|---|---|\n");
        let base = runs[0].1;
        for (label, r) in &runs {
            let z = |c: &str, s: &str| -> String {
                if std::ptr::eq(*r, base) {
                    "—".into()
                } else {
                    format!("{:+.1}", (num(r, c) - num(base, c)) / num(r, s).hypot(num(base, s)))
                }
            };
            let _ = writeln!(
                md,
                "| {label} | {:.0} | {:.3} ± {:.3} | {} | {:.2} ± {:.2} | {} | {:.1} ± {:.1} | {} |",
                num(r, "ions"), num(r, "R"), num(r, "R_se"), z("R", "R_se"), num(r, "Y"), num(r, "Y_se"),
                z("Y", "Y_se"), num(r, "Rp_A"), num(r, "Rp_se"), z("Rp_A", "Rp_se")
            );
        }
    }
    std::fs::write(format!("{dir}/validation.md"), &md)?;
    println!("{md}");
    println!("Figures and table written to {dir}/");
    Ok(())
}
