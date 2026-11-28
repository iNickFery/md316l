"""Independent verification of the force routine with LAMMPS.

    md316l export --out results/crosscheck
    python3 tools/lammps_crosscheck.py results/crosscheck potentials/FeNiCr_Zhou2018.eam.alloy

Needs the LAMMPS Python module with the MANYBODY package (pip install lammps).
"""
import sys
from lammps import lammps

work, potential = sys.argv[1], sys.argv[2]


def new():
    return lammps(cmdargs=["-log", "none", "-screen", "none"])


# 1) Metal-metal EAM: same published table, independent implementation.
lmp = new()
for c in ["units metal", "atom_style atomic", "boundary p p p", "atom_modify map array sort 0 0",
          f"read_data {work}/config.data", "pair_style eam/alloy",
          f"pair_coeff * * {potential} Fe Ni Cr",
          "compute f all property/atom fx fy fz", "thermo_style custom step pe", "run 0"]:
    lmp.command(c)
energy = lmp.get_thermo("pe")
n = lmp.get_natoms()
ids = lmp.numpy.extract_atom("id")[:n]
f = lmp.numpy.extract_atom("f")[:n]
theirs = {int(i): f[k].copy() for k, i in enumerate(ids)}
lines = open(f"{work}/forces_md316l.txt").read().split("\n")
ours_energy = float(lines[0])
if n != len([x for x in lines[1:] if x]):
    sys.exit("atom counts differ")
dmax = 0.0
sq = 0.0
fsq = 0.0
for line in lines[1:]:
    if not line:
        continue
    i, *v = line.split()
    for a, b in zip(map(float, v), theirs[int(i)]):
        dmax = max(dmax, abs(a - b))
        sq += (a - b) ** 2
        fsq += b ** 2
version = lmp.version()
lmp.close()
out = [f"LAMMPS version {version}, {n} atoms (Fe70 Cr18 Ni12, random displacements)",
       f"potential energy  md316l {ours_energy:.6f} eV   LAMMPS {energy:.6f} eV   "
       f"difference {abs(ours_energy - energy) / n:.2e} eV/atom",
       f"force components  rms difference {(sq / (3 * n)) ** 0.5:.2e} eV/A, largest {dmax:.2e} eV/A "
       f"(rms force {(fsq / (3 * n)) ** 0.5:.3f} eV/A)"]

ediff = abs(ours_energy - energy) / n
frms = (sq / (3 * n)) ** 0.5
worst_dimer = 0.0

# 2) Short-range N-Fe repulsion against the LAMMPS implementation of ZBL.
out.append("N-Fe dimer (ZBL region):   r (A)   md316l (eV)   LAMMPS pair zbl (eV)   rel. difference")
for line in open(f"{work}/dimer_md316l.csv").read().split("\n")[1:]:
    if not line:
        continue
    r, ours = map(float, line.split(","))
    lmp = new()
    for c in ["units metal", "atom_style atomic", "boundary f f f", "region box block -50 50 -50 50 -50 50",
              "create_box 2 box", "create_atoms 1 single 0 0 0", f"create_atoms 2 single {r} 0 0",
              "mass 1 14.007", "mass 2 55.845", "pair_style zbl 30.0 40.0", "pair_coeff 1 1 7 7",
              "pair_coeff 2 2 26 26", "pair_coeff 1 2 7 26", "thermo_style custom step pe", "run 0"]:
        lmp.command(c)
    v = lmp.get_thermo("pe")  # total energy: "metal" units are not normalised per atom
    lmp.close()
    worst_dimer = max(worst_dimer, abs(ours - v) / v)
    out.append(f"{'':27s}{r:5.2f}   {ours:11.4f}   {v:20.4f}   {abs(ours - v) / v:.2e}")
text = "\n".join(out)
print(text)
open(f"{work}/crosscheck.txt", "w").write(text + "\n")

# Acceptance limits (the interpolation of the potential table differs slightly between the codes).
passed = ediff < 1e-8 and frms < 1e-4 and dmax < 1e-3 and worst_dimer < 1e-6
print("RESULT: cross-check " + ("passed" if passed else "FAILED"))
sys.exit(0 if passed else 1)
