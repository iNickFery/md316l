#!/usr/bin/env python3
"""Compares new results with the reference results stored in reference/.

    python3 tools/compare.py production NEWDIR            full default 'run'
    python3 tools/compare.py impact NEWDIR RUNNAME...     NEWDIR/RUNNAME against reference/validation
    python3 tools/compare.py regression NEWDIR            first ions of reference/validation/E500
    python3 tools/compare.py diffusion NEWDIR             bulk diffusion runs
    python3 tools/compare.py bca NEWDIR                   regenerated RustBCA data

Two levels of agreement are reported:
  IDENTICAL   every number is the same as in the reference (expected on ubuntu-24.04 with the
              pinned Rust version on a 64-bit Intel/AMD processor with AVX2).
  CONSISTENT  the numbers differ but agree within the statistical uncertainty. Molecular
              dynamics is chaotic, so a different system library or processor type can change
              individual trajectories without changing the physics. Please check why.
Anything else is DIFFERENT and the script exits with an error. With --strict, CONSISTENT is
an error as well. Only the Python standard library is used.
"""
import csv
import math
import os
import re
import sys
from pathlib import Path

REF = Path(__file__).resolve().parent.parent / "reference"
Z_LIMIT = 4.0   # largest accepted difference in combined standard errors
results = []    # (item, verdict, detail)


def text(path):
    return Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")


def rows(path):
    return list(csv.DictReader(text(path).splitlines()))


def add(item, verdict, detail=""):
    results.append((item, verdict, detail))


def z_test(item, pairs):
    """pairs: (name, new value, new error, reference value, reference error)."""
    worst, name = 0.0, "-"
    for label, a, sa, b, sb in pairs:
        err = math.hypot(sa, sb)
        z = abs(a - b) / err if err > 0 else (0.0 if a == b else math.inf)
        if math.isnan(z):
            z = math.inf
        if z >= worst:
            worst, name = z, label
    verdict = "CONSISTENT" if worst <= Z_LIMIT else "DIFFERENT"
    add(item, verdict, f"largest difference {worst:.1f} standard errors ({name})")


def impact_run(new, name):
    new, ref = Path(new) / name, REF / "validation" / name
    a, b = rows(new / "summary.csv")[0], rows(ref / "summary.csv")[0]
    a.pop("wall_s"), b.pop("wall_s")
    if a == b and text(new / "impacts.csv") == text(ref / "impacts.csv"):
        add(name, "IDENTICAL", f"{b['ions']} ions")
        return
    settings = ["energy_eV", "angle_deg", "ions", "cells", "window_fs", "dt_max_fs", "dx_max_A",
                "morse_scale", "stop_scale", "seed"]
    wrong = [k for k in settings if a[k] != b[k]]
    if wrong:
        add(name, "DIFFERENT", "settings differ: " + ", ".join(wrong))
        return
    z_test(name, [(q, float(a[q]), float(a[q + s]), float(b[q]), float(b[q + s]))
                  for q, s in (("R", "_se"), ("Y", "_se"), ("retained", "_se"))]
           + [("Rp", float(a["Rp_A"]), float(a["Rp_se"]), float(b["Rp_A"]), float(b["Rp_se"]))])


def regression(new):
    got = text(Path(new) / "impacts.csv").splitlines()
    ref = text(REF / "validation" / "E500" / "impacts.csv").splitlines()
    n = len(got) - 1
    if n < 1:
        add("regression", "DIFFERENT", "no impacts found")
    elif got == ref[:n + 1]:
        add("regression", "IDENTICAL", f"first {n} impacts at 500 eV")
    else:
        # few ions: compare the means with the full reference run
        def stats(lines):
            data = list(csv.DictReader(lines))
            out = {}
            for key, values in (
                    ("R", [float(r["fate"] == "reflected") for r in data]),
                    ("Y", [float(int(r["sput_Fe"]) + int(r["sput_Ni"]) + int(r["sput_Cr"])) for r in data])):
                m = sum(values) / len(values)
                var = sum((v - m) ** 2 for v in values) / max(len(values) - 1, 1)
                out[key] = (m, math.sqrt(var / len(values)))
            return out
        a, b = stats(got), stats(ref)
        z_test("regression", [(k, *a[k], *b[k]) for k in a])


def production(new):
    new, ref = Path(new), REF / "production"

    def clean(p):
        return re.sub(r"; wall time \d+ s", "", text(p))

    names = ["summary.txt", "timeseries.csv", "depths.csv", "events.csv", "single_ion.csv",
             "msd_anneal.csv", "diffusion.csv"]
    missing = [f for f in names if not (new / f).is_file()]
    if missing:
        add("production", "DIFFERENT", "missing files: " + ", ".join(missing))
        return
    differing = [f for f in names if clean(new / f) != clean(ref / f)]
    if not differing:
        add("production", "IDENTICAL", ", ".join(names))
        return

    def values(p):
        t = text(p)
        out = {}
        for key, pattern in (("retained", r"retained fraction\) : ([\d.]+) ± ([\d.]+)"),
                             ("R", r"Reflection coefficient R_N\s+: ([\d.]+) ± ([\d.]+)"),
                             ("Y", r"Sputtering yield Y \(metal/ion\)\s+: ([\d.]+) ± ([\d.]+)")):
            m = re.search(pattern, t)
            out[key] = (float(m[1]), float(m[2])) if m else (math.nan, 0.0)
        return out

    first = r"^Ion energy.*\n.*\n\d+ replicas x \d+ ions"
    a_head = re.search(first, text(new / "summary.txt"), re.M)
    b_head = re.search(first, text(ref / "summary.txt"), re.M)
    if not a_head or a_head[0] != b_head[0]:
        add("production", "DIFFERENT", "run settings differ from the reference run")
        return
    a, b = values(new / "summary.txt"), values(ref / "summary.txt")
    z_test("production", [(k, *a[k], *b[k]) for k in a])
    add("differing files", "CONSISTENT", ", ".join(differing))


def diffusion(new):
    def load(folder):
        lines = text(Path(folder) / "diffusion_runs.csv").splitlines()
        data = {(float(r["temperature_K"]), int(r["replica"])): r for r in csv.DictReader(lines[1:])}
        return lines[0], data

    head_a, a = load(new)
    head_b, b = load(REF / "diffusion_bulk")
    if head_a != head_b or set(a) != set(b):
        add("diffusion", "DIFFERENT", f"settings or set of runs differ ({len(a)} runs, reference {len(b)})")
        return
    for t in sorted({k[0] for k in b}):
        keys = [k for k in b if k[0] == t]
        name = f"diffusion {t:.0f} K"
        if all(a[k] == b[k] for k in keys):
            add(name, "IDENTICAL", f"{len(keys)} runs")
            continue

        def mean(data):
            v = [float(data[k]["D_cm2_s"]) for k in keys]
            m = sum(v) / len(v)
            se = math.sqrt(sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1) / len(v))
            return m, max(se, 0.1 * abs(m))
        z_test(name, [("D", *mean(a), *mean(b))])


def bca(new):
    a, b = rows(Path(new) / "bca.csv"), rows(REF / "validation" / "bca.csv")
    key = lambda r: (r["potential"], r["E"])
    a, b = {key(r): r for r in a}, {key(r): r for r in b}
    if set(a) != set(b):
        add("bca", "DIFFERENT", "different set of points")
        return
    if a == b:
        add("bca", "IDENTICAL", f"{len(b)} points")
        return
    # Monte Carlo noise with 100 000 ions: small absolute and relative differences are allowed.
    bad, worst = [], 0.0
    for k in b:
        for q, absolute, relative in (("R", 0.01, 0.0), ("Y", 0.01, 0.03), ("Rp", 0.05, 0.02)):
            x, y = float(a[k][q]), float(b[k][q])
            ratio = abs(x - y) / (absolute + relative * abs(y))
            worst = max(worst, ratio)
            if not ratio <= 1.0:
                bad.append(f"{k[0]} {k[1]} eV {q}")
    add("bca", "DIFFERENT" if bad else "CONSISTENT",
        ", ".join(bad) if bad else f"largest difference {100 * worst:.0f}% of the tolerance")


def main():
    args = [a for a in sys.argv[1:] if a != "--strict"]
    strict = "--strict" in sys.argv
    if len(args) < 2:
        sys.exit(__doc__)
    mode, new, extra = args[0], args[1], args[2:]
    try:
        if mode == "impact" and extra:
            for name in extra:
                impact_run(new, name)
        elif mode in ("regression", "production", "diffusion", "bca"):
            {"regression": regression, "production": production, "diffusion": diffusion, "bca": bca}[mode](new)
        else:
            sys.exit(__doc__)
    except (OSError, KeyError, ValueError, IndexError) as error:
        add(mode, "DIFFERENT", f"cannot compare: {error!r}")
    table = [f"### Comparison with reference: {mode}", "", "| item | result | detail |", "|---|---|---|"]
    table += [f"| {i} | {v} | {d} |" for i, v, d in results]
    print("\n".join(table))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write("\n".join(table) + "\n\n")
    verdicts = {v for _, v, _ in results}
    if "CONSISTENT" in verdicts:
        print("::warning::results are statistically consistent with the reference but not identical")
    if not results or "DIFFERENT" in verdicts or (strict and "CONSISTENT" in verdicts):
        sys.exit(1)


if __name__ == "__main__":
    main()
