"""
experiments.py - Un experimento por cada testbench del repositorio Mosbious_2025_Spikcore,
adaptado a lo que se puede hacer físicamente con el Analog Discovery 3.

  repo (xschem/ngspice)                              experimento aquí
  -------------------------------------------------  -----------------------------------------
  switch_matrix/.../tb_swmatrix_24_by_10             swmatrix   (programación + lazo por cada bus)
  tb_core_analogs/tb_AH_neuron                       ah_neuron  (pulsos de 1 nA, 1us/5us, v_bias 0.49)
  (curva f(I), no está en el repo pero hace falta)   ah_tuning  (barrido de corriente y v_bias)
  tb_top/top.sch  y  tb_AH_neuron_arr                ah_array   (varias neuronas, analizador lógico)
  tb_core_analogs/tb_synapse                         synapse    (V_S 1.3..3.3 V, exc/inh, carga por pulso)
  (caracterización DC de la sinapsis)                synapse_bias
  tb_core_analogs/tb_neuron_synapse                  network    (sinapsis->neurona->sinapsis->neurona vía matriz)
  tb_core_analogs/tb_LIF_comp                        lif        (10 nA desde 2 us)
  (curva f(I) del LIF)                               lif_tuning

No replicables directamente (bloques internos sin pin): tb_ota_*, tb_phaseUpulse, tb_nvdiv,
tb_schmitt_trigger, tb_TG_bootstrapped (se prueban indirectamente), tb_synapse_pc (compara dos
esquemas en simulación; en el chip solo está uno), tb_LIF_ring (no está en la versión del padframe).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from analysis import digital_spikes, pulse_charge, spike_rate
from board import BiasBank, awg_of, inject_level, synapse_current
from spikcore import DigitalPins, SwitchMatrixConfig, program_switch_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "references")


def plt():
    import matplotlib.pyplot as p
    return p


def ref(name):
    path = os.path.join(REF, name + ".csv")
    if not os.path.exists(path):
        return None
    return np.genfromtxt(path, delimiter=",", names=True, deletechars="")


# ----------------------------------------------------------------------------------------
class Bench:
    """Une el equipo (AD3 o gemelo), la placa, la matriz y la carpeta de resultados."""

    def __init__(self, dev, board, outdir, mock=False, interactive=True):
        self.dev, self.board, self.out = dev, board, outdir
        self.mock, self.interactive = mock, interactive
        self.vdd = board["chip"]["vdd"]
        self.probes = dict(board["scope"])
        sm = board["swmatrix"]
        self.sm_ok = sm.get("available", False)
        self.pins = DigitalPins(sm["EN"], sm["CLK"], sm["DATA"], sm.get("en_apply_level", 1)) if self.sm_ok else None
        self.sw = SwitchMatrixConfig(board["chip"].get("swmatrix_pins"))
        self.bias = None
        self.label = "gemelo" if mock else "medido"
        os.makedirs(outdir, exist_ok=True)

    # ---- interacción ----
    def ask(self, msg):
        if self.mock:
            print(f"   [gemelo] (se asume hecho) {msg}")
        elif not self.interactive:
            print(f"   [AVISO] {msg}")
        else:
            input(f"\n>>> {msg}\n    Enter para continuar... ")

    def setup(self, title, probes=None, jumpers=None, notes=()):
        print(f"\n=== {title} ===")
        for n in notes:
            print(f"   - {n}")
        if jumpers:
            txt = ", ".join(f"{k.split(':', 1)[1]} {'CONECTADO' if v else 'ABIERTO'} ({k.split(':')[0]})"
                            for k, v in jumpers.items())
            self.ask(f"Configura los puentes de la placa: {txt}")
            if self.mock:
                self.dev.jumpers.update(jumpers)
        if probes:
            self.ensure_probes(probes)

    def ensure_probes(self, probes: dict):
        changes = {c: p for c, p in probes.items() if self.probes.get(c) != p}
        # una punta que quedó en un nodo que ahora mide otro canal se desconecta (no cargar dos veces)
        for c, p in list(self.probes.items()):
            if c not in probes and p in probes.values():
                changes[c] = ""
        if changes:
            txt = ", ".join(f"canal {c}+ -> {p or 'DESCONECTADO'}" for c, p in changes.items())
            self.ask(f"Mueve las puntas del osciloscopio: {txt} (los '-' a GND)")
            self.probes.update(changes)
            if self.mock:
                self.dev.probes.update(changes)

    # ---- encendido ----
    def power_up(self):
        d = self.dev
        d.awg_off()
        ch_inj = awg_of(self.board, "inject")
        if ch_inj is not None:
            d.set_awg_limits(ch_inj, -1.0, 5.0)     # maneja R_inj de cientos de MOhm, no un pin
        print(f"[TB] VDD = {self.vdd} V")
        d.supply_set(vplus=self.vdd)
        time.sleep(0.3)
        self.bias = BiasBank(d, self.board, self.ask)
        # sinapsis apagadas y neuronas con reset moderado hasta que cada experimento decida
        self.set_bias(V_EX=0.0, V_INH=self.vdd, VAH_bias=0.6)
        if self.sm_ok:
            self.program(SwitchMatrixConfig(self.board["chip"].get("swmatrix_pins")), quiet=True)

    def set_bias(self, **kw):
        for k, v in kw.items():
            if k in self.board["bias"]:
                self.bias.set(k, v)

    def program(self, cfg: SwitchMatrixConfig, quiet=False):
        if not self.sm_ok:
            raise RuntimeError("board['swmatrix']['available'] = false: no se puede programar la matriz")
        program_switch_matrix(self.dev, cfg, self.pins, self.board["swmatrix"].get("t_half", 20e-6),
                              verbose=not quiet)
        self.sw = cfg
        if not quiet:
            cfg.to_csv(os.path.join(self.out, "swmatrix_config.csv"))

    # ---- estímulos ----
    def _check_inject(self, pin, current, v):
        if not -1.0 <= v <= 5.0:
            R = self.board["inject"][pin].get("R", float("nan"))
            raise ValueError(f"{current*1e9:.2f} nA en {pin} requiere W={v:.2f} V (fuera de -1..5 V) con "
                             f"R_inj={R/1e6:.0f} MOhm: baja R_inj en la placa/board.json o la corriente")

    def inject_dc(self, pin, current, v_node=None):
        v_node = self.board["neuron_v_mem"] if v_node is None else v_node
        v = inject_level(self.board, pin, current, v_node)
        self._check_inject(pin, current, v)
        self.dev.awg_dc(awg_of(self.board, pin), v)
        return v

    def inject_pulses(self, pin, i_amp, td, pw, per, v_node=None, start=True):
        """PULSE(0 i_amp td - - pw per) de corriente: el 'cero' es V_awg = V_nodo."""
        v_node = self.board["neuron_v_mem"] if v_node is None else v_node
        v_hi = inject_level(self.board, pin, i_amp, v_node)
        self._check_inject(pin, i_amp, v_hi)
        self.dev.awg_pulse(awg_of(self.board, pin), v_node, v_hi, td, pw, per, start=start)
        return v_node, v_hi

    # ---- medición ----
    def _chan(self, pin):
        for c, p in self.probes.items():
            if p == pin:
                return int(c) - 1
        raise KeyError(f"{pin} no tiene punta de osciloscopio")

    def scope(self, pins, fs, duration, trigger_awg=None, pre=0.0):
        chans = [self._chan(p) for p in pins]
        trig = {"source": "awg", "channel": trigger_awg} if trigger_awg is not None else None
        t, d = self.dev.scope_capture(fs=fs, duration=duration, channels=tuple(chans), ranges=5.0,
                                      offsets=1.65, trigger=trig, pre_trigger=pre)
        return t, {p: d[c] for p, c in zip(pins, chans)}

    def scope_avg(self, pins, fs, duration, trigger_awg, n_avg, pre=0.0):
        acc = None
        for _ in range(n_avg):
            t, d = self.scope(pins, fs, duration, trigger_awg, pre)
            acc = {p: d[p].copy() for p in pins} if acc is None else {p: acc[p] + d[p] for p in pins}
        return t, {p: acc[p] / n_avg for p in pins}

    def logic(self, pins, fs, duration, trigger_awg=None):
        lm = self.board["logic"]
        dios = [lm[p] for p in pins if p in lm]
        t, d = self.dev.logic_capture(fs, duration, dios, trigger_awg=trigger_awg)
        return t, {p: d[lm[p]] for p in pins if p in lm}

    def both(self, scope_pins, logic_pins, fs, duration, trigger_awg):
        lm = self.board["logic"]
        chans = tuple(self._chan(p) for p in scope_pins)
        dios = [lm[p] for p in logic_pins if p in lm]
        (ts, ds), (tl, dl) = self.dev.capture_both(
            {"fs": fs, "duration": duration, "channels": chans, "ranges": 5.0, "offsets": 1.65},
            {"fs": fs, "duration": duration, "channels": dios}, trigger_awg)
        return (ts, {p: ds[c] for p, c in zip(scope_pins, chans)}), (tl, {p: dl[lm[p]] for p in logic_pins if p in lm})

    # ---- guardado ----
    def save(self, name, **arrays):
        np.savez_compressed(os.path.join(self.out, name + ".npz"), **arrays)

    def save_json(self, name, obj):
        with open(os.path.join(self.out, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=float)

    def fig(self, fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, name + ".png"), dpi=130)
        print(f"   -> {name}.png")


# ----------------------------------------------------------------------------------------
# swmatrix: tb_swmatrix_24_by_10
# ----------------------------------------------------------------------------------------
P_SWMATRIX = {"pin_a": "VIN_S0", "pin_b": "VIN_S1", "buses": list(range(1, 11)), "freq": 2e3,
              "v_hi": 1.0, "fs": 1e6, "duration": 2e-3}


def exp_swmatrix(b: Bench, p):
    """Programa la cadena de 250 bits y comprueba cada bus con un lazo VIN_S0 -> bus -> VIN_S1."""
    a, c = p["pin_a"], p["pin_b"]
    ch = awg_of(b.board, a)
    if ch is None:
        raise RuntimeError(f"Ningún AWG maneja {a} directamente (board['awg'])")
    b.setup("Matriz de conmutación (tb_swmatrix_24_by_10)", probes={"1": a, "2": c},
            notes=[f"W{ch+1} maneja {a}; {c} queda flotando salvo que la matriz lo una a {a}",
                   "Ambos pines son entradas de compuerta (sinapsis): inyectar ahí es inocuo",
                   "Prueba: para cada bus, unir los dos pines -> debe pasar la señal; todo abierto -> aislado"])
    b.dev.awg_square(ch, 0.0, p["v_hi"], p["freq"], 50.0)
    rows = []

    def measure(label, cfg, apply=True):
        b.program(cfg, quiet=True)
        if not apply:   # deja EN en nivel de desplazamiento (TG abiertas)
            pins = b.pins
            b.dev.dio_write(pins.mask, pins.word(1 - pins.en_apply, 0, 0))
        t, d = b.scope([a, c], p["fs"], p["duration"])
        amp_a = np.percentile(d[a], 95) - np.percentile(d[a], 5)
        amp_b = np.percentile(d[c], 95) - np.percentile(d[c], 5)
        ratio = amp_b / amp_a if amp_a > 1e-3 else np.nan
        rows.append({"caso": label, "amp_a": amp_a, "amp_b": amp_b, "transferencia": ratio})
        print(f"   {label:28s} {a}: {amp_a:.3f} Vpp  {c}: {amp_b:.3f} Vpp  -> {ratio:.3f}")
        return t, d

    measure("todo abierto", SwitchMatrixConfig(b.sw.pins))
    traces = {}
    for bus in p["buses"]:
        cfg = SwitchMatrixConfig(b.sw.pins).connect(bus, a, c)
        traces[bus] = measure(f"BUS{bus}", cfg)
    measure("BUS1 con EN en desplazamiento", SwitchMatrixConfig(b.sw.pins).connect(1, a, c), apply=False)
    only_a = SwitchMatrixConfig(b.sw.pins).connect(1, a).connect(2, c)
    measure("a en BUS1, b en BUS2", only_a)
    b.program(SwitchMatrixConfig(b.sw.pins), quiet=True)
    b.dev.awg_dc(ch, 0.0)
    ok_bus = [r["transferencia"] > 0.9 for r in rows if r["caso"].startswith("BUS") and "EN" not in r["caso"]]
    iso = [r["transferencia"] < 0.1 for r in rows if not r["caso"].startswith("BUS") or "EN" in r["caso"]]
    print(f"[SW] buses OK: {sum(ok_bus)}/{len(ok_bus)} ; aislamiento OK: {sum(iso)}/{len(iso)}")
    b.save_json("swmatrix_summary", rows)
    P = plt()
    fig, ax = P.subplots(figsize=(10, 4))
    names = [r["caso"] for r in rows]
    ax.bar(range(len(rows)), [r["transferencia"] for r in rows],
           color=["C2" if ("BUS" in n and "EN" not in n) else "C7" for n in names])
    ax.set_xticks(range(len(rows)), names, rotation=60, ha="right", fontsize=8)
    ax.axhline(1.0, color="k", lw=0.5)
    ax.set_ylabel(f"V({c}) / V({a})")
    ax.set_title("Transferencia por bus de la matriz de conmutación")
    b.fig(fig, "swmatrix")
    return rows


# ----------------------------------------------------------------------------------------
# ah_neuron: tb_AH_neuron
# ----------------------------------------------------------------------------------------
P_AH = {"neuron": 0, "i_amp": 1e-9, "i_scale": 1.0, "td": 1e-6, "pw": 1e-6, "per": 5e-6,
        "v_bias": 0.49, "duration": 20e-3, "fs": 1e6}


def exp_ah_neuron(b: Bench, p):
    """tb_AH_neuron: pulsos de corriente de 1 nA (1 us cada 5 us) en I_IN, salida VOUT."""
    k = p["neuron"]
    pin_i, pin_o = f"I_IN{k}", f"VOUT_{k}"
    i_amp = p["i_amp"] * p["i_scale"]
    R = b.board["inject"][pin_i].get("R", float("nan"))
    b.setup("Neurona AH (tb_AH_neuron)", probes={"1": pin_o},
            jumpers={f"inject:{pin_i}": True},
            notes=[f"Repo: I = PULSE(0 1n 1u 10n 10n 1u 5u), v_bias=0.49 V, RL=250k, 5 ms",
                   f"Aquí: I = {i_amp*1e9:.2f} nA en pulsos de {p['pw']*1e6:g} us cada {p['per']*1e6:g} us "
                   f"(promedio {i_amp*p['pw']/p['per']*1e9:.2f} nA) vía R_inj = {R/1e6:.0f} MOhm",
                   "NO pongas una punta en I_IN (1 MOhm||24 pF mata la neurona); para ver la membrana usa un buffer",
                   "Con pads el umbral sube (~0.7-0.9 nA de fuga): el estímulo literal (0.2 nA promedio) "
                   "probablemente NO dispare; prueba --set i_scale=6 o ah_tuning"])
    b.set_bias(VAH_bias=p["v_bias"])
    ch = awg_of(b.board, pin_i)
    v_lo, v_hi = b.inject_pulses(pin_i, i_amp, p["td"], p["pw"], p["per"], start=False)
    print(f"   W{ch+1}: {v_lo:.3f} V (I=0) <-> {v_hi:.3f} V (I={i_amp*1e9:.2f} nA)")
    t, d = b.scope([pin_o], p["fs"], p["duration"], trigger_awg=ch)
    b.inject_dc(pin_i, 0.0)
    v = d[pin_o]
    ts, rate = spike_rate(t, v)
    res = {"n_spikes": len(ts), "rate_hz": rate, "i_amp_nA": i_amp * 1e9,
           "i_avg_nA": i_amp * p["pw"] / p["per"] * 1e9, "v_bias": p["v_bias"]}
    print(f"[AH] {len(ts)} spikes, f = {rate:.1f} Hz")
    b.save("ah_neuron", t=t, vout=v, spikes=ts)
    b.save_json("ah_neuron_summary", res)
    P = plt()
    fig, axs = P.subplots(2, 1, figsize=(12, 6.5), sharex=False)
    axs[0].plot(t * 1e3, v, lw=0.8, label=f"{b.label} {pin_o}")
    r1 = ref("ah_neuron_board")
    if r1 is not None:
        sc = min((1, 3, 6), key=lambda s: abs(s - p["i_scale"]))
        axs[0].plot(r1["t"] * 1e3, r1[f"vout_x{sc}"], "C3--", lw=0.8, label=f"SPICE con pads+placa (x{sc})")
    axs[0].set_xlabel("t [ms]")
    axs[0].set_ylabel("V [V]")
    axs[0].legend(loc="upper right")
    axs[0].grid(True)
    axs[0].set_title(f"AH{k}: {i_amp*1e9:.2f} nA, {p['pw']*1e6:g}/{p['per']*1e6:g} us, v_bias={p['v_bias']} V")
    r0 = ref("ah_neuron_repo")
    if r0 is not None:
        axs[1].plot(r0["t"] * 1e3, r0["vout"], "k", lw=0.8, label="tb del repo (sin pads): vout")
        axs[1].plot(r0["t"] * 1e3, r0["vmem"], "C1", lw=0.6, label="tb del repo: vmem")
        axs[1].legend(loc="upper right")
        axs[1].set_xlabel("t [ms]")
        axs[1].grid(True)
    b.fig(fig, "ah_neuron")
    return res


# ----------------------------------------------------------------------------------------
# ah_tuning: f(I) con varios v_bias
# ----------------------------------------------------------------------------------------
P_AH_TUNING = {"neuron": 0, "v_bias_list": [0.49, 0.55, 0.60], "i_min": 0.3e-9, "i_max": 8e-9,
               "n_points": 14, "duration": 30e-3, "fs": 200e3, "settle": 0.05}


def exp_ah_tuning(b: Bench, p):
    """Curva f(I) de la neurona AH para varios VAH_bias (corriente DC por R_inj)."""
    k = p["neuron"]
    pin_i, pin_o = f"I_IN{k}", f"VOUT_{k}"
    b.setup("Curva f(I) de la neurona AH", probes={"1": pin_o}, jumpers={f"inject:{pin_i}": True},
            notes=["Corriente DC por R_inj; el cero de corriente es V_W1 = V_mem ~ 1.28 V",
                   "La ventana de disparo la fijan la fuga del pad (abajo) y VAH_bias (arriba)"])
    R = b.board["inject"][pin_i]["R"]
    i_hi_max = (5.0 - b.board["neuron_v_mem"]) / R
    currents = np.geomspace(p["i_min"], min(p["i_max"], i_hi_max), p["n_points"])
    rows = []
    for vb in p["v_bias_list"]:
        b.set_bias(VAH_bias=vb)
        for i in currents:
            b.inject_dc(pin_i, i)
            time.sleep(p["settle"])
            t, d = b.scope([pin_o], p["fs"], p["duration"])
            ts, rate = spike_rate(t, d[pin_o])
            stuck = float(len(ts) <= 1 and np.median(d[pin_o]) > 1.65)
            rows.append((vb, i, rate, stuck))
            print(f"   v_bias={vb:.2f} V  I={i*1e9:6.2f} nA  ->  {rate:8.1f} Hz {'(salida pegada en alto)' if stuck else ''}")
    b.inject_dc(pin_i, 0.0)
    a = np.array(rows)
    np.savetxt(os.path.join(b.out, "ah_tuning.csv"), a, delimiter=",",
               header="v_bias,i_in,rate_hz,stuck_high", comments="")
    P = plt()
    fig, ax = P.subplots(figsize=(9, 6))
    rb = ref("ah_tuning_board")
    for j, vb in enumerate(p["v_bias_list"]):
        m = a[:, 0] == vb
        ax.plot(a[m, 1] * 1e9, a[m, 2], "o-", color=f"C{j}", label=f"{b.label} v_bias={vb:.2f}")
        if rb is not None and np.any(np.isclose(rb["v_bias"], vb)):
            mm = np.isclose(rb["v_bias"], vb)
            ax.plot(rb["i_in"][mm] * 1e9, rb["rate_hz"][mm], "--", color=f"C{j}", alpha=0.6,
                    label=f"SPICE pads+placa v_bias={vb:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("Corriente de entrada [nA]")
    ax.set_ylabel("Frecuencia [Hz]")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(fontsize=8)
    ax.set_title(f"Neurona AH{k}: curva de sintonización")
    b.fig(fig, "ah_tuning")
    return a


# ----------------------------------------------------------------------------------------
# ah_array: tb_top (5 neuronas) / tb_AH_neuron_arr (3 neuronas a 1.6 V)
# ----------------------------------------------------------------------------------------
P_AH_ARRAY = {"variant": "top", "neurons": [0, 1, 2, 3], "i_scale": 1.0, "v_bias": None,
              "duration": 20e-3, "fs": 1e6, "td": 1e-6, "pw": 1e-6, "per": 5e-6}
ARRAY_VARIANTS = {"top": {"currents": [1.0e-9, 1.1e-9, 0.9e-9, 0.95e-9, 0.8e-9], "vdd_ah": 3.3, "v_bias": 0.49,
                          "ref": "ah_array_top"},
                  "arr": {"currents": [1.0e-9, 1.1e-9, 0.6e-9], "vdd_ah": 1.6, "v_bias": 0.50,
                          "ref": "ah_array_arr"}}


def exp_ah_array(b: Bench, p):
    """tb_top / tb_AH_neuron_arr: varias neuronas con corrientes distintas, analizador lógico."""
    var = ARRAY_VARIANTS[p["variant"]]
    neurons = [n for n in p["neurons"] if n < len(var["currents"]) and f"I_IN{n}" in b.board["inject"]]
    targets = {n: var["currents"][n] * p["i_scale"] for n in neurons}
    v_bias = p["v_bias"] if p["v_bias"] is not None else var["v_bias"]
    vm = b.board["neuron_v_mem"]
    n0 = neurons[0]
    R0 = b.board["inject"][f"I_IN{n0}"]["R"]
    notes = [f"Repo: corrientes {', '.join(f'{c*1e9:.2f}' for c in var['currents'])} nA (pulsos 1u/5u), "
             f"v_bias={var['v_bias']}, VDD_AH={var['vdd_ah']} V"]
    if var["vdd_ah"] != b.vdd and b.board["power"].get("VDD_AH") == "V+":
        notes.append(f"VDD_AH comparte V+ ({b.vdd} V) en esta placa: no se puede usar {var['vdd_ah']} V "
                     "(necesitas otra fuente para VDD_AH)")
    notes.append("Un solo AWG alimenta todas las R_inj: las corrientes relativas las fijan las R de la placa")
    ideal = {n: R0 * targets[n0] / targets[n] for n in neurons}
    notes.append("Para replicar las proporciones del repo: " +
                 ", ".join(f"R_inj{n} = {ideal[n]/1e6:.0f} MOhm" for n in neurons))
    obs = [f"VOUT_{n}" for n in neurons]
    scope_pins = obs[:2]
    b.setup(f"Arreglo de neuronas AH ({'tb_top' if p['variant'] == 'top' else 'tb_AH_neuron_arr'})",
            probes={"1": scope_pins[0], "2": scope_pins[1] if len(scope_pins) > 1 else b.probes["2"]},
            jumpers={f"inject:I_IN{n}": True for n in neurons}, notes=notes)
    b.set_bias(VAH_bias=v_bias)
    ch = awg_of(b.board, f"I_IN{n0}")
    v_lo, v_hi = b.inject_pulses(f"I_IN{n0}", targets[n0], p["td"], p["pw"], p["per"], start=False)
    actual = {n: (v_hi - vm) / b.board["inject"][f"I_IN{n}"]["R"] for n in neurons}
    for n in neurons:
        print(f"   neurona {n}: objetivo {targets[n]*1e9:.2f} nA, con la R de la placa {actual[n]*1e9:.2f} nA")
    logic_ok = b.vdd >= 2.5 and all(o in b.board["logic"] for o in obs)
    if logic_ok:
        (ts, ds), (tl, dl) = b.both(scope_pins, obs, p["fs"], p["duration"], ch)
    else:
        ts, ds = b.scope(scope_pins, p["fs"], p["duration"], trigger_awg=ch)
        tl, dl = ts, {o: ds[o] > 1.65 for o in scope_pins}
    b.inject_dc(f"I_IN{n0}", 0.0)
    rows = []
    for n, o in zip(neurons, obs):
        if o in dl:
            st, rate = digital_spikes(tl, dl[o])
            rows.append({"neuron": n, "i_nA": actual[n] * 1e9, "n_spikes": len(st), "rate_hz": rate})
            print(f"[AH{n}] {len(st)} spikes, {rate:.1f} Hz")
    b.save("ah_array", t_scope=ts, t_logic=tl, **{f"scope_{k}": v for k, v in ds.items()},
           **{f"logic_{k}": v for k, v in dl.items()})
    b.save_json("ah_array_summary", rows)
    P = plt()
    fig, axs = P.subplots(3, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1.3, 1.3]})
    for o in scope_pins:
        axs[0].plot(ts * 1e3, ds[o], lw=0.7, label=o)
    axs[0].legend(loc="upper right")
    axs[0].set_ylabel("V")
    axs[0].set_title(f"Salidas ({b.label}, osciloscopio)")
    ev = [digital_spikes(tl, dl[o])[0] * 1e3 for o in obs if o in dl]
    axs[1].eventplot(ev, colors=[f"C{i}" for i in range(len(ev))])
    axs[1].set_yticks(range(len(ev)), [o for o in obs if o in dl])
    axs[1].set_title(f"Spikes ({b.label}, analizador lógico)")
    rr = ref(var["ref"])
    if rr is not None:
        evr = []
        for n in neurons:
            key = f"vout_{n}"
            if key in rr.dtype.names:
                evr.append(spike_rate(rr["t"], rr[key])[0] * 1e3)
        axs[2].eventplot(evr, colors=[f"C{i}" for i in range(len(evr))])
        axs[2].set_yticks(range(len(evr)), [f"VOUT_{n}" for n in neurons][:len(evr)])
        axs[2].set_title("Simulación del repo (sin pads, 5 ms)")
    for a_ in axs:
        a_.set_xlabel("t [ms]")
        a_.grid(True, alpha=0.4)
    b.fig(fig, "ah_array")
    return rows


# ----------------------------------------------------------------------------------------
# synapse: tb_synapse
# ----------------------------------------------------------------------------------------
P_SYNAPSE = {"syn": 0, "vs_list": [1.3, 1.8, 2.3, 2.8, 3.3], "v_ex": 3.3, "v_inh": 0.0,
             "td": 0.0, "pw": 0.5e-6, "per": 5e-6, "duration": 20e-6, "fs": 100e6, "n_avg": 16,
             "pre": 0.05, "modes": ["exc", "inh"]}


def exp_synapse(b: Bench, p):
    """tb_synapse: spikes de V_S en VIN_S, corriente y carga por pulso en VOUT_S, exc e inh."""
    k = p["syn"]
    pin_in, pin_out = f"VIN_S{k}", f"VOUT_S{k}"
    ch = awg_of(b.board, pin_in)
    if ch is None:
        raise RuntimeError(f"Ningún AWG maneja {pin_in} (board['awg'])")
    ld = b.board["loads"][pin_out]
    cpar = b.board["parasitics"]
    tau = ld["R"] * (cpar["c_pad"] + cpar["c_board"] + cpar["c_scope"])
    b.setup("Sinapsis (tb_synapse)", probes={"1": pin_out, "2": pin_in},
            jumpers={f"load:{pin_out}": True, f"drive:{pin_in}": True},
            notes=["Repo: spike PULSE(0 V_S 0 10n 10n 0.5u 5u), V_S=1.3..3.3, V_EX=3.3, V_INH=0, "
                   "RL=25k a 1.65 V; v_ctrl cambia a los 9 us",
                   "Aquí v_ctrl es un bit del registro de la matriz: exc e inh se miden en corridas separadas",
                   f"Carga: {ld.get('type', 'R')} {ld['R']/1e3:.1f} kOhm a {ld.get('v', 0)} V; "
                   f"tau = R*(pad+placa+punta) ~ {tau*1e9:.0f} ns (los pulsos de 0.5 us se suavizan; "
                   "la CARGA por pulso se conserva y es la métrica principal)"])
    b.set_bias(V_EX=p["v_ex"], V_INH=p["v_inh"])
    results, traces = [], {}
    for mode in p["modes"]:
        cfg = SwitchMatrixConfig(b.sw.pins).synapse(k, mode)
        if b.sm_ok:
            b.program(cfg, quiet=True)
        for vs in p["vs_list"]:
            b.dev.awg_pulse(ch, 0.0, vs, p["td"], p["pw"], p["per"], start=False)
            t, d = b.scope_avg([pin_out, pin_in], p["fs"], p["duration"], ch, p["n_avg"], pre=p["pre"])
            i = synapse_current(b.board, pin_out, d[pin_out], r_scope=b.board["parasitics"]["r_scope"])
            q = pulse_charge(t, i, p["td"], p["pw"], p["per"])
            ipk = i.max() if mode == "exc" else i.min()
            results.append({"mode": mode, "v_s": vs, "i_peak_uA": ipk * 1e6,
                            "q_pulse_fC": float(np.mean(q) * 1e15) if len(q) else np.nan})
            traces[(mode, vs)] = (t, i, d[pin_in])
            print(f"   {mode} V_S={vs:.1f} V: pico {ipk*1e6:7.2f} uA, carga/pulso {results[-1]['q_pulse_fC']:8.1f} fC")
    b.dev.awg_dc(ch, 0.0)
    b.set_bias(V_EX=0.0, V_INH=b.vdd)
    b.save_json("synapse_summary", results)
    b.save("synapse", **{f"{m}_{vs}_t": tr[0] for (m, vs), tr in traces.items()},
           **{f"{m}_{vs}_i": tr[1] for (m, vs), tr in traces.items()})
    P = plt()
    fig, axs = P.subplots(1, 3, figsize=(15, 4.8))
    rs = ref("synapse_repo")
    for j, mode in enumerate(p["modes"]):
        for n, vs in enumerate(p["vs_list"]):
            t, i, _ = traces[(mode, vs)]
            axs[j].plot(t * 1e6, i * 1e6, color=f"C{n}", lw=0.9, label=f"V_S={vs}")
            if rs is not None and f"i_VS{vs:.1f}" in rs.dtype.names:
                m = (rs["t"] >= 10e-6) if mode == "inh" else (rs["t"] < 9e-6)
                axs[j].plot((rs["t"][m] - (10e-6 if mode == "inh" else 0)) * 1e6, rs[f"i_VS{vs:.1f}"][m] * 1e6,
                            "--", color=f"C{n}", lw=0.6, alpha=0.7)
        axs[j].set_title(f"{'Excitatoria (v_ctrl=0)' if mode == 'exc' else 'Inhibitoria (v_ctrl=1)'}  "
                         "— punteado: tb del repo")
        axs[j].set_xlabel("t [us]")
        axs[j].set_ylabel("I_out [uA]")
        axs[j].grid(True, alpha=0.4)
        axs[j].legend(fontsize=7)
    for mode, mk in (("exc", "o-"), ("inh", "s-")):
        rr = [r for r in results if r["mode"] == mode]
        if rr:
            axs[2].plot([r["v_s"] for r in rr], [r["q_pulse_fC"] for r in rr], mk, label=f"{b.label} {mode}")
    if rs is not None:
        qe, qi = [], []
        for vs in p["vs_list"]:
            col = f"i_VS{vs:.1f}"
            if col in rs.dtype.names:
                qe.append(np.mean(pulse_charge(rs["t"], rs[col], 0.0, 0.5e-6, 5e-6, n_pulses=2)) * 1e15)
                m = rs["t"] >= 10e-6
                qi.append(np.mean(pulse_charge(rs["t"][m], rs[col][m], 10e-6, 0.5e-6, 5e-6, n_pulses=2)) * 1e15)
        axs[2].plot(p["vs_list"][:len(qe)], qe, "k--", label="repo exc")
        axs[2].plot(p["vs_list"][:len(qi)], qi, "k:", label="repo inh")
    axs[2].set_xlabel("V_S [V]")
    axs[2].set_ylabel("Carga por pulso [fC]")
    axs[2].grid(True, alpha=0.4)
    axs[2].legend(fontsize=8)
    b.fig(fig, "synapse")
    return results


# ----------------------------------------------------------------------------------------
# synapse_bias: corriente DC vs V_EX / V_INH
# ----------------------------------------------------------------------------------------
P_SYN_BIAS = {"syn": 0, "v_in": 3.3, "v_ex_list": [0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0, 1.5],
              "v_inh_list": [2.8, 2.7, 2.6, 2.5, 2.3, 2.0, 1.5], "fs": 1e6, "duration": 10e-3}


def exp_synapse_bias(b: Bench, p):
    """Corriente DC de la sinapsis vs V_EX y V_INH."""
    k = p["syn"]
    pin_in, pin_out = f"VIN_S{k}", f"VOUT_S{k}"
    ch = awg_of(b.board, pin_in)
    ld = b.board["loads"][pin_out]
    b.setup("Sinapsis: corriente DC vs V_EX / V_INH", probes={"1": pin_out},
            jumpers={f"load:{pin_out}": True, f"drive:{pin_in}": True},
            notes=[f"Entrada fija en {p['v_in']} V; resolución ~0.5 mV/{ld['R']/1e3:.0f}k = "
                   f"{0.5e-3/ld['R']*1e9:.0f} nA (para corrientes sub-umbral usa un TIA de 1-10 MOhm)"])
    b.dev.awg_dc(ch, p["v_in"])
    rows = []
    for mode, lst in (("exc", p["v_ex_list"]), ("inh", p["v_inh_list"])):
        if b.sm_ok:
            b.program(SwitchMatrixConfig(b.sw.pins).synapse(k, mode), quiet=True)
        for v in lst:
            if mode == "exc":
                b.set_bias(V_EX=v, V_INH=b.vdd)
            else:
                b.set_bias(V_EX=0.0, V_INH=v)
            time.sleep(0.02)
            t, d = b.scope([pin_out], p["fs"], p["duration"])
            i = float(np.mean(synapse_current(b.board, pin_out, d[pin_out], r_scope=b.board["parasitics"]["r_scope"])))
            rows.append((0 if mode == "exc" else 1, v, i))
            print(f"   {mode} bias={v:.2f} V -> I = {i*1e6:9.3f} uA")
    b.dev.awg_dc(ch, 0.0)
    b.set_bias(V_EX=0.0, V_INH=b.vdd)
    a = np.array(rows)
    np.savetxt(os.path.join(b.out, "synapse_bias.csv"), a, delimiter=",", header="mode_inh,v_bias,i_out", comments="")
    P = plt()
    fig, axs = P.subplots(1, 2, figsize=(12, 4.5))
    tb = ref("table_synapse")
    for j, (mode, lab) in enumerate((("exc", "V_EX"), ("inh", "V_INH"))):
        m = a[:, 0] == j
        axs[j].semilogy(a[m, 1], np.abs(a[m, 2]) * 1e6, "o", label=f"{b.label} (carga de la placa)")
        if tb is not None:
            mm = (tb["mode_inh"] == j) & np.isclose(tb["v_in"], p["v_in"], atol=0.05)
            axs[j].semilogy(tb["v_bias"][mm], np.abs(tb["i_out"][mm]) * 1e6, "k--",
                            label="SPICE (salida fija a 1.65 V)")
        axs[j].set_xlabel(lab + " [V]")
        axs[j].set_ylabel("|I_out| [uA]")
        axs[j].grid(True, which="both", alpha=0.4)
        axs[j].legend(fontsize=8)
    b.fig(fig, "synapse_bias")
    return a


# ----------------------------------------------------------------------------------------
# network: tb_neuron_synapse
# ----------------------------------------------------------------------------------------
P_NETWORK = {"v_ex": 0.37, "v_ex_list": [0.37, 0.40, 0.42, 0.45], "v_inh": 0.0, "v_bias": 0.6,
             "v_spike": 3.3, "pw": 0.5e-6, "per": 15e-6, "duration": 20e-3, "fs": 1e6}


def exp_network(b: Bench, p):
    """tb_neuron_synapse: red sinapsis->neurona armada con la matriz, barrido de V_EX."""
    if not b.sm_ok:
        raise RuntimeError("La red necesita la matriz de conmutación (board['swmatrix'])")
    ch = awg_of(b.board, "VIN_S0")
    cfg = SwitchMatrixConfig(b.sw.pins)
    cfg.net("spike fan-out", "VIN_S0", "VIN_S1")
    cfg.net("S0 -> N0", "VOUT_S0", "I_IN0")
    cfg.net("S1 -> N1", "VOUT_S1", "I_IN1")
    cfg.net("N1 -> S2", "VOUT_1", "VIN_S2")
    cfg.net("S2 -> N2", "VOUT_S2", "I_IN2")
    for s in (0, 1, 2):
        cfg.synapse(s, "exc")
    rn = ref("network_board")
    exp_note = ""
    if rn is not None:
        m = np.isclose(rn["v_ex"], p["v_ex"])
        if m.any():
            exp_note = "SPICE con pads a este V_EX: " + ", ".join(
                f"N{int(n)}={r:.0f} Hz" for n, r in zip(rn["neuron"][m], rn["rate_hz"][m]))
    b.setup("Red sinapsis -> neurona (tb_neuron_synapse)", probes={"1": "VOUT_0", "2": "VOUT_2"},
            jumpers={**{f"inject:I_IN{n}": False for n in range(3)},
                     **{f"load:VOUT_S{n}": False for n in range(3)}, "drive:VIN_S0": True},
            notes=["Repo (esquemático con el arreglo desconectado): spike 0.5us/15us -> sinapsis -> neuronas; "
                   "ve=0.37, vi=0 (vi2=0.3), v_bias=0.6, 500 us",
                   "En el chip V_EX y V_INH son comunes a todas las sinapsis",
                   "Las conexiones se hacen con la matriz (buses internos); quita las R_inj y las cargas de VOUT_S",
                   "Cada nodo de la red tiene 2 pads (~4.4 pF + placa): la red es ~100x más lenta que sin pads",
                   exp_note or "Si no hay spikes, sube V_EX (0.42-0.52 V) o baja v_bias"])
    b.set_bias(V_INH=p["v_inh"], VAH_bias=p["v_bias"])
    b.program(cfg)
    outs = ["VOUT_0", "VOUT_1", "VOUT_2"]
    v_list = list(p["v_ex_list"]) if p.get("v_ex_list") else [p["v_ex"]]
    if p["v_ex"] not in v_list:
        v_list.insert(0, p["v_ex"])
    rows, runs = [], {}
    for vex in v_list:
        b.set_bias(V_EX=vex)
        b.dev.awg_pulse(ch, 0.0, p["v_spike"], 0.0, p["pw"], p["per"], start=False)
        if all(o in b.board["logic"] for o in outs):
            (ts, ds), (tl, dl) = b.both(["VOUT_0", "VOUT_2"], outs, p["fs"], p["duration"], ch)
        else:
            ts, ds = b.scope(["VOUT_0", "VOUT_2"], p["fs"], p["duration"], trigger_awg=ch)
            tl, dl = ts, {o: ds[o] > 1.65 for o in ds}
        b.dev.awg_dc(ch, 0.0)
        runs[vex] = (ts, ds, tl, dl)
        for o in outs:
            if o in dl:
                st, rate = digital_spikes(tl, dl[o])
                stuck = bool(len(st) <= 1 and dl[o][-len(dl[o]) // 4:].mean() > 0.9)
                rows.append({"v_ex": vex, "salida": o, "n_spikes": len(st), "rate_hz": rate, "pegada_alto": stuck})
                print(f"[NET] V_EX={vex:.2f}  {o}: {len(st):4d} spikes, {rate:8.1f} Hz {'(pegada en alto)' if stuck else ''}")
    b.set_bias(V_EX=0.0, V_INH=b.vdd)
    b.program(SwitchMatrixConfig(b.sw.pins), quiet=True)
    score = {v: sum(r["n_spikes"] for r in rows if r["v_ex"] == v and not r["pegada_alto"]) for v in runs}
    v_show = p["v_ex"] if score.get(p["v_ex"], 0) > 2 else max(score, key=score.get)
    ts, ds, tl, dl = runs[v_show]
    b.save("network", t_scope=ts, t_logic=tl, **{f"scope_{k}": v for k, v in ds.items()},
           **{f"logic_{k}": v for k, v in dl.items()})
    b.save_json("network_summary", {"rates": rows, "params": p})
    P = plt()
    fig, axs = P.subplots(4, 1, figsize=(12, 10.5))
    for o in ds:
        axs[0].plot(ts * 1e3, ds[o], lw=0.7, label=o)
    axs[0].legend(loc="upper right")
    axs[0].set_title(f"Red en el chip: V_EX={v_show} V, v_bias={p['v_bias']} V")
    for j, o in enumerate(outs):
        rr = [r for r in rows if r["salida"] == o]
        axs[3].plot([r["v_ex"] for r in rr], [r["rate_hz"] for r in rr], "o-", color=f"C{j}", label=f"{b.label} {o}")
    if rn is not None:
        for j in range(3):
            m = rn["neuron"] == j
            axs[3].plot(rn["v_ex"][m], rn["rate_hz"][m], "--", color=f"C{j}", alpha=0.6, label=f"SPICE pads N{j}")
    axs[3].set_xlabel("V_EX [V]")
    axs[3].set_ylabel("f [Hz]")
    axs[3].legend(fontsize=7, ncol=2)
    axs[3].grid(True, alpha=0.4)
    ev = [digital_spikes(tl, dl[o])[0] * 1e3 for o in outs if o in dl]
    axs[1].eventplot(ev, colors=["C0", "C1", "C2"][:len(ev)])
    axs[1].set_yticks(range(len(ev)), [o for o in outs if o in dl])
    axs[1].set_title(f"Spikes ({b.label})")
    rc = ref("network_chip")
    if rc is not None:
        evr = [spike_rate(rc["t"], rc[k])[0] * 1e3 for k in ("o0", "o1", "o2")]
        axs[2].eventplot(evr, colors=["C0", "C1", "C2"])
        axs[2].set_yticks(range(3), ["N0", "N1", "N2"])
        axs[2].set_title("Simulación sin pads (versión realizable del tb del repo, 0.5 ms)")
    for a_ in axs[:3]:
        a_.set_xlabel("t [ms]")
        a_.grid(True, alpha=0.4)
    b.fig(fig, "network")
    return rows


# ----------------------------------------------------------------------------------------
# lif: tb_LIF_comp
# ----------------------------------------------------------------------------------------
P_LIF = {"i_in": 10e-9, "td": 2e-6, "duration": 1e-3, "fs": 20e6}
P_LIF_TUNING = {"i_list": [2e-9, 5e-9, 10e-9, 20e-9, 30e-9], "duration": 2e-3, "fs": 10e6, "settle": 0.02}


def exp_lif(b: Bench, p):
    """tb_LIF_comp: escalón de 10 nA en VIN_LIF, salida VOUT_LIF."""
    pin = "VIN_LIF"
    ch = awg_of(b.board, pin)
    if "VOUT_LIF" not in b.board.get("buffered", []):
        print("   [AVISO] VOUT_LIF sin buffer: la punta (24 pF) puede alterar al LIF (ver README)")
    b.setup("LIF_comp (tb_LIF_comp)", probes={"1": "VOUT_LIF"}, jumpers={f"inject:{pin}": True},
            notes=["Repo: I = 10 nA desde 2 us, 300 us, v_rew=0 (en el top v_rew = VSS)",
                   "No pongas punta en VIN_LIF (es el nodo que integra)",
                   "SPICE: con solo los pads dispara cada ~190 us a 10 nA; con +5 pF en VIN_LIF y VOUT_LIF queda "
                   "TRABADO en disparo, y con +5 pF solo en VOUT_LIF conmuta de forma anómala -> R_inj pegada al "
                   "pin y VOUT_LIF a través de un seguidor de baja capacitancia"])
    v_node = b.board["lif_v_in"]
    v_hi = inject_level(b.board, pin, p["i_in"], v_node)
    b.dev.awg_pulse(ch, v_node, v_hi, p["td"], 1.5 * p["duration"], 2 * p["duration"], start=False)
    t, d = b.scope(["VOUT_LIF"], p["fs"], p["duration"], trigger_awg=ch)
    b.dev.awg_dc(ch, v_node)
    v = d["VOUT_LIF"]
    ts, rate = spike_rate(t, v, threshold=2.1, min_gap=5e-6)   # reposo en v_ref~1.65 V, spike a ~2.6 V
    res = {"n_spikes": len(ts), "rate_hz": rate, "i_nA": p["i_in"] * 1e9}
    print(f"[LIF] {len(ts)} spikes, f = {rate:.0f} Hz")
    b.save("lif", t=t, vout=v)
    b.save_json("lif_summary", res)
    P = plt()
    fig, ax = P.subplots(figsize=(12, 4.5))
    ax.plot(t * 1e6, v, lw=0.7, label=f"{b.label} VOUT_LIF")
    rl = ref("lif_comp_repo")
    if rl is not None:
        ax.plot(rl["t"] * 1e6, rl["vout"], "k--", lw=0.6, alpha=0.7, label="tb del repo (sin pads)")
    ax.set_xlabel("t [us]")
    ax.set_ylabel("V")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.4)
    ax.set_title(f"LIF_comp con {p['i_in']*1e9:.1f} nA")
    b.fig(fig, "lif")
    return res


def exp_lif_tuning(b: Bench, p):
    """Curva f(I) del LIF_comp."""
    pin = "VIN_LIF"
    b.setup("Curva f(I) del LIF_comp", probes={"1": "VOUT_LIF"}, jumpers={f"inject:{pin}": True})
    rows = []
    for i in p["i_list"]:
        b.inject_dc(pin, i, v_node=b.board["lif_v_in"])
        time.sleep(p["settle"])
        t, d = b.scope(["VOUT_LIF"], p["fs"], p["duration"])
        v = d["VOUT_LIF"]
        _, rate = spike_rate(t, v, threshold=2.1, min_gap=5e-6)
        rows.append((i, rate))
        print(f"   I={i*1e9:5.1f} nA -> {rate:9.0f} Hz")
    b.inject_dc(pin, 0.0, v_node=b.board["lif_v_in"])
    a = np.array(rows)
    np.savetxt(os.path.join(b.out, "lif_tuning.csv"), a, delimiter=",", header="i_in,rate_hz", comments="")
    P = plt()
    fig, ax = P.subplots(figsize=(8, 5))
    ax.plot(a[:, 0] * 1e9, a[:, 1], "o-", label=b.label)
    rb = ref("lif_comp_board")
    if rb is not None and "estado" in rb.dtype.names:
        for mask, mk, lab in ((rb["c_in_extra"] < 0, "k^", "SPICE sin pads (tb del repo)"),
                              ((rb["c_in_extra"] == 0) & (rb["c_out_extra"] == 0), "ks", "SPICE solo pads")):
            if mask.any():
                ax.plot(rb["i_in"][mask] * 1e9, rb["rate_hz"][mask], mk, label=lab)
    ax.set_xlabel("I [nA]")
    ax.set_ylabel("f [Hz]")
    ax.grid(True, alpha=0.4)
    ax.legend()
    b.fig(fig, "lif_tuning")
    return a


EXPERIMENTS = {
    "swmatrix": (exp_swmatrix, P_SWMATRIX),
    "ah_neuron": (exp_ah_neuron, P_AH),
    "ah_tuning": (exp_ah_tuning, P_AH_TUNING),
    "ah_array": (exp_ah_array, P_AH_ARRAY),
    "synapse": (exp_synapse, P_SYNAPSE),
    "synapse_bias": (exp_synapse_bias, P_SYN_BIAS),
    "network": (exp_network, P_NETWORK),
    "lif": (exp_lif, P_LIF),
    "lif_tuning": (exp_lif_tuning, P_LIF_TUNING),
}
