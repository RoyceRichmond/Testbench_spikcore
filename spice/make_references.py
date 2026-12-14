"""
make_references.py - Regenera las referencias de simulación (CSV) que el testbench superpone
a las mediciones del Analog Discovery 3.

Reproduce con ngspice los testbenches del repositorio Mosbious_2025_Spikcore y además
genera versiones "de placa" (con el modelo reducido de pad + capacitancia de PCB) para
saber qué esperar en el chip empaquetado.

Uso (dentro del docker del chipathon / iic-osic-tools, o con ngspice + PDK gf180mcuD):
    python spice/make_references.py --pdk $PDK_ROOT/gf180mcuD
    python spice/make_references.py --pdk ... --only ah_neuron_repo synapse_repo

Requiere: ngspice >= 40 y los modelos gf180mcu (libs.tech/ngspice/{design,sm141064}.ngspice).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(HERE, "spikcore_cells.spice")

# Modelo reducido del pad analógico asig_5p0 (obtenido del pad extraído del chipathon con
# análisis AC: 2.1-2.2 pF y ~0.53 nS de conductancia hacia tierra en 0.2-3 V)
C_PAD, G_PAD = 2.2e-12, 0.53e-9
C_BOARD = 5e-12          # pista + zócalo + conector (estimado)


# ----------------------------------------------------------------------------------------
def read_raw(path):
    """Lector de .raw binario de ngspice (uno o varios plots)."""
    data = open(path, "rb").read()
    plots, pos = [], 0
    while pos < len(data):
        hdr, names = {}, []
        while True:
            end = data.index(b"\n", pos)
            line = data[pos:end].decode("latin-1")
            pos = end + 1
            if line.startswith("Binary:"):
                break
            if ":" in line and not line.startswith("\t"):
                k, v = line.split(":", 1)
                hdr[k.strip()] = v.strip()
                if k.strip() == "Variables":
                    for _ in range(int(hdr["No. Variables"])):
                        end = data.index(b"\n", pos)
                        names.append(data[pos:end].decode("latin-1").split()[1].lower())
                        pos = end + 1
        nv, npt = int(hdr["No. Variables"]), int(hdr["No. Points"])
        arr = np.frombuffer(data[pos:pos + 8 * nv * npt], dtype=np.float64).reshape(npt, nv)
        pos += 8 * nv * npt
        plots.append({n: arr[:, i] for i, n in enumerate(names)})
    return plots


def header(pdk_ngspice):
    m = pdk_ngspice
    return f"""
.include {m}/design.ngspice
.lib {m}/sm141064.ngspice typical
.lib {m}/sm141064.ngspice cap_mim
.lib {m}/sm141064.ngspice res_typical
.lib {m}/sm141064.ngspice moscap_typical
.lib {m}/sm141064.ngspice mimcap_typical
.include {CELLS}
.options method=gear
"""


def run(netlist, workdir, name):
    path = os.path.join(workdir, name + ".spice")
    with open(path, "w") as f:
        f.write(netlist)
    r = subprocess.run(["ngspice", "-b", path], cwd=workdir, capture_output=True, text=True)
    if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower().replace("errorcheck", ""):
        tail = "\n".join((r.stdout + r.stderr).splitlines()[-15:])
        if not os.path.exists(os.path.join(workdir, name + ".raw")):
            raise RuntimeError(f"ngspice falló en {name}:\n{tail}")
    return read_raw(os.path.join(workdir, name + ".raw"))


def resample(t, y, tmax, n):
    tt = np.linspace(0, tmax, n)
    return tt, np.interp(tt, t, y)


def save_csv(path, cols: dict, comment=""):
    names = list(cols)
    arr = np.column_stack([cols[k] for k in names])
    np.savetxt(path, arr, delimiter=",", header=",".join(names), comments="", fmt="%.6g")
    if comment:
        with open(path + ".txt", "w", encoding="utf-8") as f:
            f.write(comment.strip() + "\n")


def pad(node, tag, n_pads=1, board=True):
    c = n_pads * C_PAD + (C_BOARD if board else 0.0)
    g = n_pads * G_PAD
    return f"Cp_{tag} {node} 0 {c:.4g}\nGp_{tag} {node} 0 {node} 0 {g:.4g}\n"


# ----------------------------------------------------------------------------------------
# Testbenches
# ----------------------------------------------------------------------------------------
def ah_neuron_repo(H, wd, out):
    """tb_core_analogs/tb_AH_neuron: pulsos de 1 nA (1 us cada 5 us), v_bias 0.49 V, 250k."""
    net = H + """
VDD vdd 0 3.3
VB vbias 0 0.49
I0 0 vmem PULSE(0 1n 1u 10n 10n 1u 5u)
X1 vdd vmem vout 0 vbias AH_neuron
RL vout 0 250k
.control
tran 100n 5m
write ah_neuron_repo.raw v(vout) v(vmem)
.endc
.end
"""
    d = run(net, wd, "ah_neuron_repo")[-1]
    t, vo = resample(d["time"], d["v(vout)"], 5e-3, 5001)
    _, vm = resample(d["time"], d["v(vmem)"], 5e-3, 5001)
    save_csv(os.path.join(out, "ah_neuron_repo.csv"), {"t": t, "vout": vo, "vmem": vm},
             "tb_AH_neuron del repo (sin pads): I=PULSE(0 1n 1u 10n 10n 1u 5u), v_bias=0.49, VDD=3.3, RL=250k")


def _ah_array(H, wd, out, name, currents, vdd, vbias, comment):
    lines = [H, f"VDD vdd 0 {vdd}", f"VB vbias 0 {vbias}"]
    for k, i in enumerate(currents):
        lines += [f"I{k} 0 vmem{k} PULSE(0 {i:.4g} 1u 10n 10n 1u 5u)",
                  f"X{k} vdd vmem{k} vout{k} 0 vbias AH_neuron", f"RL{k} vout{k} 0 250k"]
    saves = " ".join(f"v(vout{k})" for k in range(len(currents)))
    lines += [".control", "tran 100n 5m", f"write {name}.raw {saves}", ".endc", ".end"]
    d = run("\n".join(lines), wd, name)[-1]
    cols = {}
    for k in range(len(currents)):
        t, y = resample(d["time"], d[f"v(vout{k})"], 5e-3, 5001)
        cols["t"] = t
        cols[f"vout_{k}"] = y
    save_csv(os.path.join(out, name + ".csv"), cols, comment)


def ah_array_top(H, wd, out):
    _ah_array(H, wd, out, "ah_array_top", [1.0e-9, 1.1e-9, 0.9e-9, 0.95e-9, 0.8e-9], 3.3, 0.49,
              "tb_top del repo (5 neuronas AH): I = 1.0/1.1/0.9/0.95/0.8 nA en pulsos 1u/5u, v_bias=0.49, VDD=3.3")


def ah_array_arr(H, wd, out):
    _ah_array(H, wd, out, "ah_array_arr", [1.0e-9, 1.1e-9, 0.6e-9], 1.6, 0.50,
              "tb_AH_neuron_arr del repo (intención; el .sch tiene el símbolo desconectado): "
              "I = 1.0/1.1/0.6 nA pulsos 1u/5u, VDD=1.6, v_bias=0.50")


def synapse_repo(H, wd, out):
    """tb_core_analogs/tb_synapse: spike PULSE(0 V_S 0 10n 10n 0.5u 5u), ve=3.3, vi=0, RL=25k a 1.65 V."""
    cols = {}
    for k, vs in enumerate([1.3, 1.8, 2.3, 2.8, 3.3]):
        net = H + f"""
VDD vdd 0 3.3
VE ve 0 3.3
VI vi 0 0
VC vctrl 0 PULSE(0 3.3 9u 10n 10n 11u 20u)
VS spike 0 PULSE(0 {vs} 0 10n 10n 0.5u 5u)
X1 vdd spike ve vctrl out vi 0 synapse
RL out vth 25k
VTH vth 0 1.65
.control
tran 1n 20u
write syn{k}.raw v(out) v(vctrl)
.endc
.end
"""
        d = run(net, wd, f"syn{k}")[-1]
        t, vo = resample(d["time"], d["v(out)"], 20e-6, 4001)
        cols["t"] = t
        cols[f"i_VS{vs:.1f}"] = (vo - 1.65) / 25e3
        if k == 0:
            _, vc = resample(d["time"], d["v(vctrl)"], 20e-6, 4001)
            cols["v_ctrl"] = vc
    save_csv(os.path.join(out, "synapse_repo.csv"), cols,
             "tb_synapse del repo: corriente de salida I=(V-1.65)/25k; v_ctrl=0 (0-9us) exc, 1 (9-20us) inh")


def lif_comp_repo(H, wd, out):
    net = H + """
VDD vdd 0 3.3
VREW vrew 0 0
I1 0 vin DC 0 PULSE(0 10n 2u 1n 1n 1 2)
X8 vdd 0 vin vrew vout LIF_comp
.control
tran 10n 300u
write lif_comp_repo.raw v(vout) v(vin)
.endc
.end
"""
    d = run(net, wd, "lif_comp_repo")[-1]
    t, vo = resample(d["time"], d["v(vout)"], 300e-6, 6001)
    _, vi = resample(d["time"], d["v(vin)"], 300e-6, 6001)
    save_csv(os.path.join(out, "lif_comp_repo.csv"), {"t": t, "vout": vo, "vin": vi},
             "tb_LIF_comp del repo: I=10 nA desde 2 us, VDD=3.3, v_rew=0 (en el top del chip v_rew=VSS)")


def _network(H, ve, vi, vbias, with_pads, tstop, period):
    p = ""
    if with_pads:
        # cada red bus = pad de salida de sinapsis + pad de entrada de neurona (+ placa)
        p += pad("m0", "m0", 2) + pad("m1", "m1", 2) + pad("m2", "m2", 2)
        p += pad("o0", "o0", 1) + pad("o1", "o1", 2) + pad("o2", "o2", 1) + pad("spk", "spk", 2)
    return H + f"""
VDD vdd 0 3.3
VE ve 0 {ve}
VI vi 0 {vi}
VB vbias 0 {vbias}
VC c0 0 0
VS spk 0 PULSE(0 3.3 0 10n 10n 0.5u {period})
XS0 vdd spk ve c0 m0 vi 0 synapse
XN0 vdd m0 o0 0 vbias AH_neuron
XS1 vdd spk ve c0 m1 vi 0 synapse
XN1 vdd m1 o1 0 vbias AH_neuron
XS2 vdd o1 ve c0 m2 vi 0 synapse
XN2 vdd m2 o2 0 vbias AH_neuron
{p}
.control
save v(o0) v(o1) v(o2) v(m0) v(m1) v(m2)
tran 100n {tstop}
write net.raw v(o0) v(o1) v(o2) v(m0) v(m1) v(m2)
.endc
.end
"""


def network_chip(H, wd, out):
    net = _network(H, 0.37, 0.0, 0.6, False, "500u", "15u")
    d = run(net, wd, "net")[-1]
    cols = {}
    for k in ("o0", "o1", "o2", "m0", "m1", "m2"):
        t, y = resample(d["time"], d[f"v({k})"], 500e-6, 5001)
        cols["t"] = t
        cols[k] = y
    save_csv(os.path.join(out, "network_chip.csv"), cols,
             "tb_neuron_synapse (versión realizable en el chip): spike(0.5us/15us)->S0->N0 ; spike->S1->N1->S2->N2; "
             "ve=0.37 vi=0 v_bias=0.6, v_ctrl=0 (exc). o*=salidas, m*=membranas")


def network_board(H, wd, out):
    rows = []
    for ve in (0.37, 0.42, 0.47, 0.52):
        net = _network(H, ve, 0.0, 0.6, True, "10m", "15u").replace("net.raw", "netb.raw")
        d = run(net, wd, "netb")[-1]
        t = d["time"]
        for k in ("o0", "o1", "o2"):
            y = d[f"v({k})"]
            up = np.flatnonzero((y[1:] > 1.65) & (y[:-1] <= 1.65))
            rate = (len(up) - 1) / (t[up[-1]] - t[up[0]]) if len(up) > 2 else 0.0
            rows.append((ve, int(k[1]), len(up), rate))
    arr = np.array(rows)
    save_csv(os.path.join(out, "network_board.csv"),
             {"v_ex": arr[:, 0], "neuron": arr[:, 1], "n_spikes_10ms": arr[:, 2], "rate_hz": arr[:, 3]},
             "Red con pads (2.2 pF, 0.53 nS c/u) + 5 pF de placa por nodo: frecuencia de cada neurona vs V_EX")


def ah_tuning_board(H, wd, out):
    """Curva f(I) con corriente DC ideal, pad de entrada + placa, para varios v_bias."""
    rows = []
    currents = np.round(np.geomspace(0.2e-9, 30e-9, 18), 13)
    for vb in (0.45, 0.49, 0.55, 0.60):
        for i in currents:
            net = H + f"""
VDD vdd 0 3.3
VB vbias 0 {vb}
I0 0 vmem DC {i:.4g}
X1 vdd vmem vout 0 vbias AH_neuron
{pad('vmem', 'in')}{pad('vout', 'out')}RL vout 0 250k
.control
tran 2u 60m uic
write tun.raw v(vout) v(vmem)
.endc
.end
"""
            d = run(net, wd, "tun")[-1]
            t, vo = d["time"], d["v(vout)"]
            up = np.flatnonzero((vo[1:] > 1.65) & (vo[:-1] <= 1.65))
            dn = np.flatnonzero((vo[1:] < 1.65) & (vo[:-1] >= 1.65))
            rate = (len(up) - 1) / (t[up[-1]] - t[up[0]]) if len(up) > 2 else 0.0
            widths = [t[dn[dn > u][0]] - t[u] for u in up if np.any(dn > u)]
            stuck = float(vo[-1] > 1.65 and rate == 0.0)
            rows.append((vb, i, rate, np.median(widths) if widths else np.nan, stuck))
            print(f"   v_bias={vb:.2f} I={i*1e9:7.3f} nA -> f={rate:8.1f} Hz {'(saturada)' if stuck else ''}")
    a = np.array(rows)
    save_csv(os.path.join(out, "ah_tuning_board.csv"),
             {"v_bias": a[:, 0], "i_in": a[:, 1], "rate_hz": a[:, 2], "width_s": a[:, 3], "stuck_high": a[:, 4]},
             "Neurona AH con pad (2.2 pF, 0.53 nS) + 5 pF de placa en I_IN y VOUT, RL=250k, I DC ideal. "
             "stuck_high=1: la salida queda en alto (I_in > I_reset)")


def ah_neuron_board(H, wd, out):
    """El estímulo literal del tb (1 nA, 1us/5us) pero con pad + placa: qué se vería en el chip."""
    cols = {}
    for scale in (1, 3, 6):
        net = H + f"""
VDD vdd 0 3.3
VB vbias 0 0.49
I0 0 vmem PULSE(0 {scale}n 1u 10n 10n 1u 5u)
X1 vdd vmem vout 0 vbias AH_neuron
{pad('vmem', 'in')}{pad('vout', 'out')}RL vout 0 250k
.control
tran 1u 20m
write ahb.raw v(vout) v(vmem)
.endc
.end
"""
        d = run(net, wd, "ahb")[-1]
        t, vo = resample(d["time"], d["v(vout)"], 20e-3, 4001)
        _, vm = resample(d["time"], d["v(vmem)"], 20e-3, 4001)
        cols["t"] = t
        cols[f"vout_x{scale}"] = vo
        cols[f"vmem_x{scale}"] = vm
    save_csv(os.path.join(out, "ah_neuron_board.csv"), cols,
             "Estímulo del tb_AH_neuron escalado x1, x3, x6 con pad+placa en I_IN y VOUT")


def lif_comp_board(H, wd, out):
    """
    LIF_comp con pad en VIN_LIF y VOUT_LIF y C extra de placa. OJO: los casos anómalos son lentos de
    simular (pasos de tiempo muy cortos); en una máquina normal tarda decenas de minutos.
    estado: 1 = dispara normal, 0 = trabado en la fase de disparo, 2 = conmutación anómala rápida.
    """
    rows = [(-1, -1, 10e-9, 1 / 38.5e-6, 1)]       # sin pads (tb del repo)
    for c_in, c_out in ((0.0, 0.0), (0.0, 5e-12), (5e-12, 5e-12)):
        for i in (5e-9, 10e-9, 20e-9):
            net = H + f"""
VDD vdd 0 3.3
VREW vrew 0 0
I1 0 vin DC 0 PULSE(0 {i:.4g} 2u 1n 1n 1 2)
X8 vdd 0 vin vrew vout LIF_comp
Cin vin 0 {C_PAD + c_in:.4g}
Gin vin 0 vin 0 {G_PAD:.4g}
Cout vout 0 {C_PAD + c_out:.4g}
Gout vout 0 vout 0 {G_PAD:.4g}
.control
save v(vout) v(x8.phi_fire)
tran 10n 1.5m
write lifb.raw v(vout) v(x8.phi_fire)
.endc
.end
"""
            d = run(net, wd, "lifb")[-1]
            t, pf = d["time"], d["v(x8.phi_fire)"]
            up = np.flatnonzero((pf[1:] > 1.65) & (pf[:-1] <= 1.65))
            ts = t[up]
            if len(ts) > 1:                     # un disparo = ráfaga de cruces; separar por > 5 us
                ts = ts[np.concatenate([[True], np.diff(ts) > 5e-6])]
            m = t > 0.5e-3
            rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
            if np.mean(pf[m] > 1.65) > 0.5:
                est, rate = 0, 0.0
            elif rate > 30e3:
                est = 2
            else:
                est = 1
            rows.append((c_in, c_out, i, rate, est))
            print(f"   LIF Cin+{c_in*1e12:.0f}p Cout+{c_out*1e12:.0f}p I={i*1e9:5.1f} nA -> {rate:8.0f} Hz estado={est}")
    a = np.array(rows)
    save_csv(os.path.join(out, "lif_comp_board.csv"),
             {"c_in_extra": a[:, 0], "c_out_extra": a[:, 1], "i_in": a[:, 2], "rate_hz": a[:, 3], "estado": a[:, 4]},
             "LIF_comp con pad (2.2 pF, 0.53 nS) en VIN_LIF y VOUT_LIF + C extra de placa (-1 = sin pads). "
             "estado: 1 normal, 0 trabado en disparo, 2 conmutación anómala")


def cell_tables(H, wd, out):
    """Tablas DC para el gemelo: I_reset(v_bias) del AH y corrientes de la sinapsis."""
    net = H + """
VDD vdd 0 3.3
VM vmem 0 1.3
VB vbias 0 0.49
X1 vdd vmem vo1 0 vbias AH_neuron
VO vo1 0 3.3
.control
dc VB 0.30 0.85 0.005
wrdata t_reset.txt i(VM)
.endc
.end
"""
    run_txt(net, wd, "t_reset")
    r = np.loadtxt(os.path.join(wd, "t_reset.txt"))
    save_csv(os.path.join(out, "table_ah_reset.csv"), {"v_bias": r[:, 0], "i_reset": -r[:, 1]},
             "Corriente de reset del AH (vmem=1.3 V, vout=VDD) vs v_bias")
    # sinapsis: barrido de v_in para varios ve (exc) y vi (inh), salida a 1.65 V
    ves = [0.20, 0.25, 0.30, 0.35, 0.37, 0.40, 0.45, 0.50, 0.60, 0.80, 1.0, 1.5, 2.0, 3.3]
    vis = [0.0, 0.5, 1.0, 1.5, 2.0, 2.3, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.3]
    rows = []
    for mode, vals in (("exc", ves), ("inh", vis)):
        for v in vals:
            ve, vi, ctrl = (v, 3.3, 0.0) if mode == "exc" else (0.0, v, 3.3)
            net = H + f"""
VDD vdd 0 3.3
VIN vin 0 0
VE ve 0 {ve}
VI vi 0 {vi}
VC c 0 {ctrl}
XS vdd vin ve c so vi 0 synapse
VS so 0 1.65
.control
dc VIN 0 3.3 0.1
wrdata t_syn.txt i(VS)
.endc
.end
"""
            run_txt(net, wd, "t_syn")
            s = np.loadtxt(os.path.join(wd, "t_syn.txt"))
            for vin, cur in zip(s[:, 0], s[:, 1]):
                rows.append((0 if mode == "exc" else 1, v, vin, cur))
    a = np.array(rows)
    save_csv(os.path.join(out, "table_synapse.csv"),
             {"mode_inh": a[:, 0], "v_bias": a[:, 1], "v_in": a[:, 2], "i_out": a[:, 3]},
             "Corriente de salida de la sinapsis (salida a 1.65 V; + = sale de la sinapsis). "
             "mode_inh=0: v_bias=V_EX (V_INH=3.3, v_ctrl=0); mode_inh=1: v_bias=V_INH (V_EX=0, v_ctrl=1)")


def run_txt(netlist, wd, name):
    path = os.path.join(wd, name + ".spice")
    with open(path, "w") as f:
        f.write(netlist)
    subprocess.run(["ngspice", "-b", path], cwd=wd, capture_output=True, text=True, check=False)


ALL = {
    "ah_neuron_repo": ah_neuron_repo, "ah_array_top": ah_array_top, "ah_array_arr": ah_array_arr,
    "synapse_repo": synapse_repo, "lif_comp_repo": lif_comp_repo, "network_chip": network_chip,
    "cell_tables": cell_tables, "ah_tuning_board": ah_tuning_board, "ah_neuron_board": ah_neuron_board,
    "lif_comp_board": lif_comp_board, "network_board": network_board,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_pdk = os.path.join(os.environ.get("PDK_ROOT", "/foss/pdks"), os.environ.get("PDK", "gf180mcuD"))
    ap.add_argument("--pdk", default=default_pdk, help="carpeta del PDK (contiene libs.tech/ngspice)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "references"))
    ap.add_argument("--only", nargs="*", choices=list(ALL))
    args = ap.parse_args(argv)
    models = os.path.join(args.pdk, "libs.tech", "ngspice")
    if not os.path.exists(os.path.join(models, "sm141064.ngspice")):
        sys.exit(f"No encuentro los modelos en {models}")
    os.makedirs(args.out, exist_ok=True)
    H = "* referencia Spikcore\n" + header(models)
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, ".spiceinit"), "w") as f:
            f.write("set ngbehavior=hsa\nset ng_nomodcheck\noption noinit\n")
        for name in (args.only or list(ALL)):
            print(f"[ref] {name} ...", flush=True)
            ALL[name](H, wd, args.out)
    print("[ref] listo:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
