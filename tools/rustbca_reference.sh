#!/bin/sh
# Regenerates the binary-collision reference data with RustBCA at a fixed commit.
#   sh tools/rustbca_reference.sh WORKDIR     (needs git, cargo, python3)
# Writes WORKDIR/out/bca.csv and bca_depths.csv.
set -eu
COMMIT=51bee889956147e3287491d0c68957967235a33c
mkdir -p "${1:?usage: sh tools/rustbca_reference.sh WORKDIR}"
WORK=$(cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -d "$WORK/RustBCA/.git" ]; then
    git clone https://github.com/lcpp-org/RustBCA "$WORK/RustBCA"
fi
git -C "$WORK/RustBCA" checkout --quiet "$COMMIT"
# RustBCA does not commit a lock file; use the dependency versions of the reference calculation.
cp "$HERE/rustbca.Cargo.lock" "$WORK/RustBCA/Cargo.lock"
(cd "$WORK/RustBCA" && cargo build --release --locked)
python3 "$HERE/rustbca_benchmark.py" "$WORK/RustBCA/target/release/RustBCA" "$WORK/out"
