"""Binary-collision reference data: N+ -> Fe70Cr18Ni12 (amorphous target), 7 deg from normal,
computed with the published open-source code RustBCA (https://github.com/lcpp-org/RustBCA).

    git clone https://github.com/lcpp-org/RustBCA && cargo build --release   (inside RustBCA)
    python3 tools/rustbca_benchmark.py /path/to/RustBCA/target/release/RustBCA /path/to/workdir

Writes bca.csv and bca_depths.csv into the work directory.
"""
import subprocess, math, os, json, sys, statistics as st
exe = sys.argv[1]; out = sys.argv[2]
os.makedirs(out, exist_ok=True)
a0 = 3.6251
n = 4/a0**3 * 1e30  # atoms/m^3
conc = [0.70, 0.18, 0.12]
Es_target = [4.28, 4.10, 4.44]
N = 100000
res = []
profiles = ["potential,E_eV,depth_low_A,fraction_of_ions"]
for pot in ["ZBL", "KR_C"]:
    for E in [100, 200, 300, 500, 700, 1000]:
        name = f"{pot}_{E}_"
        th = math.radians(7.0)
        toml = f'''[options]
name = "{name}"
weak_collision_order = 3
electronic_stopping_mode = "LOW_ENERGY_NONLOCAL"
mean_free_path_model = "LIQUID"
interaction_potential = [["{pot}"]]
scattering_integral = [["MENDENHALL_WELLER"]]
root_finder = [[{{"NEWTON"={{max_iterations=100, tolerance=1E-6}}}}]]
num_threads = 2
num_chunks = 20
track_trajectories = false
track_recoils = true
track_recoil_trajectories = false
track_displacements = false
track_energy_losses = false
write_buffer_size = 64000
suppress_deep_recoils = false
high_energy_free_flight_paths = false
energy_min = 0.0
energy_max = 1000.0
energy_num = 10
angle_min = 0.0
angle_max = 90.0
angle_num = 10
x_min = 0.0
y_min = -1.0
z_min = -1.0
x_max = 1.0
y_max = 1.0
z_max = 1.0
x_num = 10
y_num = 10
z_num = 10

[particle_parameters]
length_unit = "ANGSTROM"
energy_unit = "EV"
mass_unit = "AMU"
N = [ {N} ]
m = [ 14.007 ]
Z = [ 7 ]
E = [ {E}.0 ]
Ec = [ 1.0 ]
Es = [ 0.0 ]
interaction_index = [ 0 ]
pos = [ [ -2.0, 0.0, 0.0 ] ]
dir = [ [ {math.cos(th):.8f}, {math.sin(th):.8f}, 0.0 ] ]
particle_input_filename = ""

[geometry_input]
length_unit = "ANGSTROM"
densities = [ {", ".join(f"{c*n*1e-30:.8f}" for c in conc)} ]
electronic_stopping_correction_factor = 1.0

[material_parameters]
energy_unit = "EV"
mass_unit = "AMU"
Eb = [ 0.0, 0.0, 0.0 ]
Es = [ {", ".join(map(str, Es_target))} ]
Ec = [ 3.0, 3.0, 3.0 ]
Z = [ 26, 24, 28 ]
m = [ 55.845, 51.996, 58.693 ]
interaction_index = [ 0, 0, 0 ]
surface_binding_model = {{"PLANAR"={{calculation="TARGET"}}}}
bulk_binding_model = "INDIVIDUAL"
'''
        open(f"{out}/{name}.toml", "w").write(toml)
        r = subprocess.run([exe, "0D", f"{name}.toml"], cwd=out, capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:]); sys.exit(1)
        def rows(kind):
            p = f"{out}/{name}{kind}.output"
            return [l.split(",") for l in open(p).read().split("\n") if l.strip()]
        refl = rows("reflected"); sput = rows("sputtered"); dep = rows("deposited")
        depth = [float(d[2]) for d in dep]
        R = len(refl)/N; Y = len(sput)/N
        byz = {z: sum(1 for s in sput if int(float(s[1])) == z)/N for z in (26, 24, 28)}
        er = sum(float(x[2]) for x in refl)/(N*E)
        bins = [0] * 40
        for d in depth:
            bins[min(max(int(d // 2), 0), 39)] += 1
        profiles += [f"{pot},{E},{2 * i},{c / N:.6f}" for i, c in enumerate(bins)]
        res.append(dict(potential=pot, E=E, R=R, RE=er, Y=Y, Y_Fe=byz[26], Y_Cr=byz[24], Y_Ni=byz[28],
                        Rp=st.mean(depth), dRp=st.pstdev(depth), retained=len(dep)/N))
        print(json.dumps(res[-1]), flush=True)
        for kind in ("reflected", "sputtered", "deposited"):
            os.remove(f"{out}/{name}{kind}.output")
keys = list(res[0])
open(f"{out}/bca.csv", "w").write("\n".join([",".join(keys)] + [",".join(str(r[k]) for k in keys) for r in res]) + "\n")
open(f"{out}/bca_depths.csv", "w").write("\n".join(profiles) + "\n")
