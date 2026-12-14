"""
twin.py - "Gemelo" del banco: simula la placa + el ASIC con la MISMA interfaz que ad3.AD3.

Sirve para correr todos los experimentos sin hardware (--mock) y para ver qué esperar.
No es SPICE: es un modelo de comportamiento calibrado con simulaciones ngspice de las celdas
del repositorio (gf180mcu typical), con el modelo reducido del pad asig_5p0 y las cargas de la placa:

  Neurona AH : membrana C (interna 70 fF + pads + placa), fuga de pad, umbral 1.28 V,
               cada transición de la salida inyecta +-106 fC por el capacitor de realimentación
               (C3), reset I_reset(VAH_bias) mientras la salida está en alto, salida con 27 kOhm.
               (reproduce la curva f(I) con pads de ngspice dentro de ~10 %)
  Sinapsis   : I_out(v_in, V_EX) / I_out(v_in, V_INH) de tablas DC + límites de compliance.
  LIF_comp   : integra en 0.675 pF (+ pads) de 0.38 a 0.95 V; salida en reposo = v_ref (1.65 V),
               spike bifásico (2.57 V 1.9 us, luego 0.8 V); se traba si hay > 3 pF extra en sus pines.
  Matriz     : ChainModel recibe EN/CLK/DATA del DIO exactamente como el chip.

La programación de la matriz, los DAC por I2C, los AWG y los canales del osciloscopio y del
analizador lógico pasan por el mismo código que en el hardware.
"""
from __future__ import annotations

import os

import numpy as np

from spikcore import ChainModel, DigitalPins, SWMATRIX_PINS

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "references")

NEURONS = 5
SYNAPSES = 6
AH_VT = 1.28            # V
AH_QFB = 106e-15        # C por transición (realimentación C3)
AH_ROUT = 27e3          # Ohm, etapa de salida
C_INT = {"I_IN": 70e-15, "VOUT": 20e-15, "VIN_S": 5e-15, "VOUT_S": 20e-15,
         "VIN_LIF": 0.675e-12, "VOUT_LIF": 20e-15}
LIF_VRESET, LIF_VTH, LIF_TSPK, LIF_VOL, LIF_VOH = 0.38, 0.95, 2.9e-6, 1.65, 2.57
LIF_TUP, LIF_VDOWN = 1.9e-6, 0.8      # spike bifásico: 2.57 V 1.9 us, 0.8 V ~1 us, reposo = v_ref
SYN_VMAX_EXC, SYN_VMIN_INH, SYN_DV = 3.09, 0.26, 0.30


def _csv(name):
    return np.genfromtxt(os.path.join(REF, name), delimiter=",", names=True, deletechars="")


class _Tables:
    def __init__(self):
        r = _csv("table_ah_reset.csv")
        self.vb, self.ir = r["v_bias"], np.maximum(r["i_reset"], 1e-15)
        s = _csv("table_synapse.csv")
        self.syn = {}
        for mode in (0, 1):
            m = s["mode_inh"] == mode
            biases = np.unique(s["v_bias"][m])
            vin = np.unique(s["v_in"][m])
            grid = np.zeros((len(biases), len(vin)))
            for i, b in enumerate(biases):
                mm = m & (s["v_bias"] == b)
                grid[i] = np.interp(vin, s["v_in"][mm], s["i_out"][mm])
            self.syn[mode] = (biases, vin, grid)

    def i_reset(self, v_bias):
        return float(np.exp(np.interp(v_bias, self.vb, np.log(self.ir))))

    def syn_curve(self, mode, bias):
        """Devuelve (v_in_grid, I(v_in)) para un bias dado (interpolación en log|I|)."""
        biases, vin, grid = self.syn[mode]
        sign = np.sign(grid[np.argmax(np.abs(grid).max(axis=1))].mean()) or 1.0
        lg = np.log(np.maximum(np.abs(grid), 1e-15))
        b = np.clip(bias, biases[0], biases[-1])
        k = np.searchsorted(biases, b)
        k = int(np.clip(k, 1, len(biases) - 1))
        w = (b - biases[k - 1]) / (biases[k] - biases[k - 1])
        cur = np.exp((1 - w) * lg[k - 1] + w * lg[k])
        return vin, sign * cur


class TwinAD3:
    scope_buffer_max = 32768
    scope_fmax = 125e6
    scope_channels = 2

    def __init__(self, board, seed=1, verbose=True, **_):
        self.board = board
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)
        self.tab = _Tables()
        ch = board["chip"]
        self.v_min, self.v_max = ch["v_pin_min"], ch["v_pin_max"]
        self.vplus = 0.0
        self.awg = {0: {"kind": "off"}, 1: {"kind": "off"}}
        self._dio_val = 0
        self._dio_oe = 0
        sm = board["swmatrix"]
        self.swpins = list(ch.get("swmatrix_pins") or SWMATRIX_PINS)
        self.chain = ChainModel(DigitalPins(sm["EN"], sm["CLK"], sm["DATA"], sm["en_apply_level"]),
                                len(self.swpins) * 10 + 10)
        self.dac = [0.0] * 4
        self.bias = {"VAH_bias": 0.0, "V_EX": 0.0, "V_INH": ch["vdd"]}
        self.probes = dict(board["scope"])
        self.jumpers = {}            # "inject:I_IN0" / "load:VOUT_S0" -> bool (abierto/cerrado)
        # estado persistente entre capturas
        self.state = {"y": np.zeros(NEURONS, bool), "lif_t": -1.0}
        self.v_state = None

    # -------- ciclo de vida --------
    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def open(self):
        if self.verbose:
            print("[TWIN] gemelo del banco (sin hardware): placa + Spikcore modelados")
        return self

    def close(self):
        self.awg_off()
        self.vplus = 0.0
        if self.verbose:
            print("[TWIN] cerrado")

    def list_devices(self):
        return [(0, "TwinAD3", "TWIN0001")]

    def set_awg_limits(self, ch, vmin, vmax):
        self.awg_limits = getattr(self, "awg_limits", {})
        self.awg_limits[ch] = (vmin, vmax)

    def _check_v(self, vmin, vmax, what):
        for ch, (lo, hi) in getattr(self, "awg_limits", {}).items():
            if what.startswith(f"W{ch+1}"):
                if vmin < lo - 1e-9 or vmax > hi + 1e-9:
                    raise ValueError(f"{what}: [{vmin:.3f}, {vmax:.3f}] V fuera de [{lo}, {hi}] V")
                return
        if vmin < self.v_min - 1e-9 or vmax > self.v_max + 1e-9:
            raise ValueError(f"{what}: rango [{vmin:.3f}, {vmax:.3f}] V fuera del límite "
                             f"seguro [{self.v_min}, {self.v_max}] V del ASIC")

    # -------- fuentes --------
    def supply_set(self, vplus=None, vminus=None):
        if vplus is not None:
            self._check_v(0, vplus, "V+")
            self.vplus = vplus

    def supplies_off(self):
        self.vplus = 0.0
        self.state = {"y": np.zeros(NEURONS, bool), "lif_t": -1.0}
        self.v_state = None

    def read_analog_io(self):
        return {"V+ [V]": self.vplus}

    # -------- AWG --------
    def awg_start(self, ch):
        self.awg[ch]["running"] = True

    def awg_dc(self, ch, v, start=True):
        self._check_v(v, v, f"W{ch+1} DC")
        self.awg[ch] = {"kind": "dc", "v": v, "running": start}

    def awg_square(self, ch, v_low, v_high, freq, duty_pct=50.0, start=True):
        self._check_v(min(v_low, v_high), max(v_low, v_high), f"W{ch+1}")
        self.awg[ch] = {"kind": "pulse", "lo": v_low, "hi": v_high, "td": 0.0,
                        "pw": duty_pct / 100 / freq, "per": 1 / freq, "running": start}

    def awg_pulse(self, ch, v_low, v_high, delay, width, period, start=True, n_max=None):
        self._check_v(min(v_low, v_high), max(v_low, v_high), f"W{ch+1} pulso")
        self.awg[ch] = {"kind": "pulse", "lo": v_low, "hi": v_high, "td": delay % period,
                        "pw": width, "per": period, "running": start}

    def awg_arbitrary(self, ch, samples_v, sample_rate, repeat=1, start=True):
        v = np.asarray(samples_v, float)
        self._check_v(v.min(), v.max(), f"W{ch+1}")
        self.awg[ch] = {"kind": "arb", "v": v, "sr": sample_rate, "repeat": repeat, "running": start}

    def awg_off(self, ch=-1):
        for c in ([0, 1] if ch == -1 else [ch]):
            self.awg[c] = {"kind": "off"}

    def _awg_wave(self, ch, t, started_at=0.0):
        a = self.awg[ch]
        k = a["kind"]
        if k == "off":
            return np.zeros_like(t)
        if k == "dc":
            return np.full_like(t, a["v"])
        tt = t - started_at
        if k == "pulse":
            ph = np.mod(tt - a["td"], a["per"])
            out = np.where(ph < a["pw"], a["hi"], a["lo"])
            return np.where(tt < 0, a["lo"], out).astype(float)     # antes de arrancar: nivel inicial
        if k == "arb":
            v, sr = a["v"], a["sr"]
            n_total = len(v) * (a["repeat"] if a["repeat"] > 0 else 10 ** 9)
            idx = np.floor(tt * sr).astype(np.int64)
            out = np.full_like(t, v[0])
            m = (idx >= 0) & (idx < n_total)
            out[m] = v[idx[m] % len(v)]
            return out
        raise ValueError(k)

    # -------- E/S digital, I2C --------
    def dio_write(self, mask, value):
        self._dio_oe |= mask
        self._dio_val = (self._dio_val & ~mask) | (value & mask)
        self.chain.update(self._dio_val)

    def dio_read(self):
        return self._dio_val

    def dio_release(self):
        self._dio_val = 0
        self._dio_oe = 0
        self.chain.update(0)

    def i2c_setup(self, scl, sda, rate_hz=100e3):
        pass

    def i2c_write(self, addr7, data):
        if addr7 != self.board["dac"]["addr"]:
            raise RuntimeError(f"I2C NAK: no hay dispositivo en 0x{addr7:02X}")
        d = list(data)
        for i in range(0, len(d) - 2, 3):            # Multi-Write: 3 bytes por canal
            b0, b1, b2 = d[i:i + 3]
            if (b0 & 0xF8) != 0x40:
                raise RuntimeError(f"comando MCP4728 no soportado: 0x{b0:02X}")
            ch = (b0 >> 1) & 3
            code = ((b1 & 0x0F) << 8) | b2
            self.dac[ch] = code / 4096 * self.board["dac"]["vref"]
            for name, src in self.board["bias"].items():
                if src["source"] == "dac" and src["channel"] == ch:
                    self.bias[name] = self.dac[ch]

    def notify_bias(self, name, value):
        src = self.board["bias"].get(name, {})
        if src.get("source") != "dac":
            self.bias[name] = value

    def _bias(self, name):
        src = self.board["bias"].get(name, {})
        if src.get("source") == "awg":
            a = self.awg[src["channel"]]
            return a.get("v", 0.0) if a["kind"] == "dc" else 0.0
        return self.bias.get(name, 0.0)

    # -------- simulación del banco --------
    def _build(self):
        b = self.board
        par = b["parasitics"]
        vdd = self.vplus
        pins = ([f"I_IN{k}" for k in range(NEURONS)] + [f"VOUT_{k}" for k in range(NEURONS)] +
                [f"VIN_S{k}" for k in range(SYNAPSES)] + [f"VOUT_S{k}" for k in range(SYNAPSES)] +
                ["VIN_LIF", "VOUT_LIF", "PIN11", "PIN12"])
        idx = {p: i for i, p in enumerate(pins)}
        parent = list(range(len(pins)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        if self.chain.applied():
            q = self.chain.q
            for bus in range(10):
                members = [self.swpins[r] for r in range(len(self.swpins)) if q[r * 10 + bus]]
                members = [m for m in members if m in idx]
                for m in members[1:]:
                    parent[find(idx[m])] = find(idx[members[0]])
        roots = sorted({find(i) for i in range(len(pins))})
        net_of = {p: roots.index(find(idx[p])) for p in pins}
        M = len(roots)
        C = np.zeros(M)
        G = np.zeros(M)                 # a tierra
        Gfix, Vfix = np.zeros(M), np.zeros(M)
        Gawg = np.zeros((M, 2))
        forced = np.full(M, -1)
        bonded = set(b["chip"]["bonded"])
        for p in pins:
            n = net_of[p]
            base = p.rstrip("0123456789")
            C[n] += C_INT.get(base if base != "VOUT_" else "VOUT", 20e-15)
            if p in bonded:
                C[n] += par["c_pad"] + par.get("c_board_pin", {}).get(p, par["c_board"])
                G[n] += par["g_pad"]
        buffered = set(b.get("buffered", []))
        for chn, p in self.probes.items():
            if p in net_of and p not in buffered:
                C[net_of[p]] += par["c_scope"]
                G[net_of[p]] += 1 / par["r_scope"]
        for p in b["logic"]:
            if p in net_of and p not in buffered:
                C[net_of[p]] += par["c_logic"]
                G[net_of[p]] += 1 / par["r_logic"]
        # cargas de la placa
        for p, ld in b["loads"].items():
            if p in net_of and self.jumpers.get("load:" + p, True):
                g = 1 / ld["R"]          # (un TIA se modela como su R a Vref)
                Gfix[net_of[p]] += g
                Vfix[net_of[p]] += g * ld.get("v", 0.0)
        # inyección por resistencia / VCCS desde el AWG de inyección
        inj_ch = 0 if str(b["awg"].get("W1")) == "inject" else 1
        vccs = np.zeros((M, 2))
        for p, inj in b["inject"].items():
            if p in net_of and self.jumpers.get("inject:" + p, True):
                if inj.get("type", "resistor") == "vccs":
                    vccs[net_of[p], inj_ch] += inj["gm"]
                    Vfix[net_of[p]] -= inj["gm"] * inj.get("v0", 0.0)   # I = gm (V - v0)
                else:
                    Gawg[net_of[p], inj_ch] += 1 / inj["R"]
        # AWG directo a un pin
        for wname, target in b["awg"].items():
            ch = 0 if wname.upper() == "W1" else 1
            if target in net_of and self.jumpers.get("drive:" + target, True):
                forced[net_of[target]] = ch
        # LIF: con mucha C externa en VIN_LIF el reset no alcanza a descargar el nodo y el
        # circuito queda trabado en la fase de disparo (ngspice: 2.2 pF ok, 7.2 pF trabado)
        c_ext_lif = C[net_of["VIN_LIF"]] - C_INT["VIN_LIF"] - par["c_pad"]
        c_ext_lout = C[net_of["VOUT_LIF"]] - C_INT["VOUT_LIF"] - par["c_pad"]
        return dict(pins=pins, net_of=net_of, M=M, C=C, G=G, Gfix=Gfix, Vfix=Vfix, Gawg=Gawg,
                    vccs=vccs, forced=forced, vdd=vdd, lif_stuck=(c_ext_lif > 3e-12) or (c_ext_lout > 3e-12))

    def _simulate(self, T, dt, t_start_awg, record, pre=0.0, t_begin=0.0):
        """Integra (Euler implícito por nodo) de -pre a T. Devuelve tiempos y voltajes de 'record'."""
        net = self._build()
        M, C, vdd = net["M"], net["C"], net["vdd"]
        n_of = net["net_of"]
        mem = np.array([n_of[f"I_IN{k}"] for k in range(NEURONS)])
        out = np.array([n_of[f"VOUT_{k}"] for k in range(NEURONS)])
        sin = np.array([n_of[f"VIN_S{k}"] for k in range(SYNAPSES)])
        sout = np.array([n_of[f"VOUT_S{k}"] for k in range(SYNAPSES)])
        lin, lout = n_of["VIN_LIF"], n_of["VOUT_LIF"]
        ctrl = self.chain.q[-10:]
        inh = np.array([bool(ctrl[q - 1]) for q in (6, 5, 4, 3, 2, 1)])
        powered = vdd > 1.0
        i_res = self.tab.i_reset(self._bias("VAH_bias")) if powered else 0.0
        vg_e, ie = self.tab.syn_curve(0, self._bias("V_EX"))
        vg_i, ii = self.tab.syn_curve(1, self._bias("V_INH"))
        if not powered:
            ie = ie * 0
            ii = ii * 0
        g_out = 1 / AH_ROUT
        lif_stuck = net["lif_stuck"]
        n_pre = int(round(pre / dt))
        n = int(round(T / dt))
        t = t_begin + (np.arange(-n_pre, n) + 0.5) * dt
        # AWG promediado dentro de cada paso (conserva la carga de pulsos cortos)
        sub = 8
        ts = t[:, None] + (np.arange(sub)[None, :] / sub - 0.5 + 0.5 / sub) * dt
        wa = np.stack([self._awg_wave(c, ts.ravel(), t_start_awg).reshape(ts.shape).mean(1) for c in (0, 1)], 1)
        wpk = np.stack([self._awg_wave(c, t, t_start_awg) for c in (0, 1)], 1)
        Gtot0 = net["G"] + net["Gfix"] + net["Gawg"].sum(1)
        num0 = net["Vfix"].copy()
        forced = net["forced"]
        fmask = forced >= 0
        V = np.zeros(M) if self.v_state is None or len(self.v_state) != M else self.v_state.copy()
        y = self.state["y"].copy() & powered
        lif_t = self.state["lif_t"]
        rec = {k: np.zeros(n) for k in record}
        rec_idx = {k: n_of[k] for k in record}
        Cdt = C / dt
        den_base = Cdt + Gtot0
        den_base[out] += g_out          # la etapa de salida siempre conecta (a 0 o a VDD)
        if lout is not None:
            den_base[lout] += 1e-3
        Gawg, vccs = net["Gawg"], net["vccs"]
        for k in range(n_pre + n):
            va = wa[k]
            I = num0 + Gawg @ va + vccs @ va
            # sinapsis
            vin = V[sin]
            vo = V[sout]
            i_e = np.interp(vin, vg_e, ie) * np.clip((SYN_VMAX_EXC - vo) / SYN_DV, 0, 1)
            i_i = np.interp(vin, vg_i, ii) * np.clip((vo - SYN_VMIN_INH) / SYN_DV, 0, 1)
            np.add.at(I, sout, np.where(inh, i_i, i_e))
            # neuronas: reset y etapa de salida
            np.add.at(I, mem, -i_res * y.astype(float))
            np.add.at(I, out, (g_out * vdd) * y.astype(float))
            # LIF: salida
            if lif_t == -2.0:
                I[lout] += 1e-3 * 2.5            # trabado en disparo
            elif lif_t >= 0:
                I[lout] += 1e-3 * (LIF_VOH if lif_t < LIF_TUP else LIF_VDOWN)
            else:
                I[lout] += 1e-3 * LIF_VOL * powered
            V = (Cdt * V + I) / den_base
            if fmask.any():
                V[fmask] = wpk[k, forced[fmask]]
            np.clip(V, -0.6, 5.6, out=V)
            if powered:
                vm = V[mem]
                up = (~y) & (vm >= AH_VT)
                dn = y & (vm <= AH_VT)
                if up.any() or dn.any():
                    kick = AH_QFB * (up.astype(float) - dn.astype(float))
                    np.add.at(V, mem, kick / C[mem])
                    y = (y | up) & ~dn
                if lif_t == -2.0:
                    V[lin] = 2.5
                elif lif_t >= 0:
                    lif_t += dt
                    if lif_t >= LIF_TSPK:
                        lif_t = -1.0
                        V[lin] = LIF_VRESET
                elif V[lin] >= LIF_VTH:
                    lif_t = -2.0 if lif_stuck else 0.0
            j = k - n_pre
            if j >= 0:
                for key, ni in rec_idx.items():
                    rec[key][j] = V[ni]
        self.state["y"] = y
        self.state["lif_t"] = lif_t
        self.v_state = V
        return t[n_pre:], rec

    def _dt_for(self, T, fs):
        fast = []
        for c in (0, 1):
            a = self.awg[c]
            if a["kind"] == "pulse":
                fast.append(min(a["pw"], a["per"] - a["pw"]) / 5)
            elif a["kind"] == "arb":
                fast.append(1 / a["sr"])
        dt = min(max(T / 100000, 5e-9), 1e-6)
        if fast:
            dt = min(dt, min(fast))
        return max(dt, T / 400000, 5e-9)

    # -------- captura --------
    def _measure(self, pins, fs, duration, trigger_awg, pre_trigger=0.0):
        n = int(round(duration * fs))
        dt = self._dt_for(duration, fs)
        pre = min(max(duration, 2e-3), 10e-3, 50000 * dt)
        t0 = -pre_trigger * duration
        if trigger_awg is not None:
            self.awg[trigger_awg]["running"] = True
            start = 0.0
        else:
            start = -1e9
        ts, rec = self._simulate(duration, dt, start, set(pins), pre=pre, t_begin=t0)
        tq = t0 + np.arange(n) / fs
        out = {p: np.interp(tq, ts, rec[p]) for p in pins}
        return tq, out

    def scope_capture(self, fs, duration=None, n_samples=None, channels=(0, 1), ranges=5.0,
                      offsets=0.0, trigger=None, pre_trigger=0.0, timeout=None):
        if duration is None:
            duration = n_samples / fs
        chans = tuple(channels)
        pins = [self.probes[str(c + 1)] for c in chans]
        awg = trigger.get("channel", 0) if trigger and trigger.get("source") == "awg" else None
        tq, out = self._measure(pins, fs, duration, awg, pre_trigger if trigger else 0.0)
        res = {}
        off = offsets if not isinstance(offsets, (list, tuple, dict)) else 1.65
        for c, p in zip(chans, pins):
            v = out[p] + 5e-4 * self.rng.standard_normal(len(tq))
            q = 5.0 / 2 ** 14
            res[c] = np.clip(np.round(v / q) * q, off - 2.5, off + 2.5)
        return tq, res

    def logic_capture(self, fs, duration, channels, trigger_awg=None, timeout=None):
        inv = {d: p for p, d in self.board["logic"].items()}
        pins = [inv[d] for d in channels if d in inv]
        tq, out = self._measure(pins, fs, duration, trigger_awg)
        return tq, {d: (out[inv[d]] > 1.5) if d in inv else np.zeros(len(tq), bool) for d in channels}

    def capture_both(self, scope, logic, awg_channel, timeout=None):
        chans = tuple(scope.get("channels", (0, 1)))
        spins = [self.probes[str(c + 1)] for c in chans]
        inv = {d: p for p, d in self.board["logic"].items()}
        lpins = [inv[d] for d in logic["channels"] if d in inv]
        T = max(scope["duration"], logic["duration"])
        fs = max(scope["fs"], logic["fs"])
        tq, out = self._measure(sorted(set(spins + lpins)), fs, T, awg_channel)
        ns = int(round(scope["duration"] * scope["fs"]))
        nl = int(round(logic["duration"] * logic["fs"]))
        ts = np.arange(ns) / scope["fs"]
        tl = np.arange(nl) / logic["fs"]
        ds = {c: np.interp(ts, tq, out[p]) + 5e-4 * self.rng.standard_normal(ns) for c, p in zip(chans, spins)}
        dl = {d: (np.interp(tl, tq, out[inv[d]]) > 1.5) if d in inv else np.zeros(nl, bool)
              for d in logic["channels"]}
        return (ts, ds), (tl, dl)
