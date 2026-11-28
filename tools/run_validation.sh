#!/bin/sh
# Single-impact validation, convergence and sensitivity runs, and bulk diffusion.
# Used both on your own computer and by .github/workflows/validation.yml.
#
#   sh tools/run_validation.sh            everything (about 2 hours on 2 cores)
#   sh tools/run_validation.sh list       names of the impact runs
#   sh tools/run_validation.sh E500       one impact run
#   sh tools/run_validation.sh report     table and figures from the finished impact runs
# Run from the project folder after 'cargo build --release'. An interrupted run continues
# where it stopped.
set -eu
BIN=${BIN:-./target/release/md316l}
OUT=${OUT:-results/validation}

# name | options
runs() {
    cat <<'LIST'
E100          --energy 100 --ions 300 --cells 8 8 10
E200          --energy 200 --ions 300 --cells 8 8 10
E300          --energy 300 --ions 300 --cells 8 8 12
E500          --energy 500 --ions 400 --cells 8 8 12
E700          --energy 700 --ions 200 --cells 8 8 16
conv_dt       --energy 500 --ions 200 --cells 8 8 12 --dx-max 0.02 --dt-max 1.0
conv_window   --energy 500 --ions 200 --cells 8 8 12 --cascade-fs 1600
conv_size     --energy 500 --ions 150 --cells 12 12 16
sens_morse070 --energy 500 --ions 200 --cells 8 8 12 --morse-scale 0.7
sens_morse130 --energy 500 --ions 200 --cells 8 8 12 --morse-scale 1.3
sens_stop070  --energy 500 --ions 200 --cells 8 8 12 --stop-scale 0.7
sens_stop130  --energy 500 --ions 200 --cells 8 8 12 --stop-scale 1.3
LIST
}

one() {
    options=$(runs | awk -v n="$1" '$1 == n { $1 = ""; print }')
    if [ -z "$options" ]; then
        echo "unknown run '$1'" >&2
        exit 1
    fi
    # a later --cascade-fs overrides the default of 800
    # shellcheck disable=SC2086
    "$BIN" impact --out "$OUT/$1" --bases 6 --cascade-fs 800 $options
}

report() {
    mkdir -p "$OUT"
    # binary-collision reference data (regenerate with tools/rustbca_benchmark.py)
    cp reference/validation/bca.csv reference/validation/bca_depths.csv "$OUT/"
    "$BIN" validate --out "$OUT"
}

case "${1:-all}" in
    list) runs | awk '{ print $1 }' ;;
    report) report ;;
    all)
        for name in $(runs | awk '{ print $1 }'); do one "$name"; done
        report
        "$BIN" diffusion --diff-temps 1450,1600,1750,1900,2050 --diff-ps 1500 --replicas 4 \
            --out results/diffusion_bulk
        ;;
    *) one "$1" ;;
esac
