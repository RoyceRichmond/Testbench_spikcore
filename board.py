"""
board.py - Descripción de la placa de prueba (qué está conectado a qué) y conversiones V<->I.

El ASIC no se conecta directo al AD3: las neuronas necesitan CORRIENTE (nA) y las sinapsis
entregan CORRIENTE (nA-uA). La placa pone las interfaces:

  W1 --R_inj (470 MOhm)--> I_INk        I = (V_W1 - V_mem) / R_inj        (o un VCCS externo)
  W2 -------------------> VIN_Sk      spikes de voltaje directos
  VOUT_Sk --R_L--> V_th               I = (V_scope - V_th) / R_L         (Thevenin: 2R a VDD y 2R a GND)
            o TIA (Rf, Vref)          I = (Vref - V_scope) / Rf
  VOUT_k  --250k--> GND               igual que en los testbenches del repo
  VAH_bias, V_EX, V_INH               DAC I2C (MCP4728) manejado por el AD3, W2 en DC, o trimmers

Todo esto se declara en board.json (ver board_example.json); aquí están los valores por defecto.
"""
from __future__ import annotations

import copy
import json

from spikcore import SWMATRIX_PINS

DEFAULT_BOARD = {
    "name": "Spikcore + Analog Discovery 3",
    "chip": {
        "vdd": 3.3,
        "v_pin_min": -0.3,
        "v_pin_max": 3.6,
        # pads con bonding según el README del repo (pines 34-55 del padframe)
        "bonded": ["I_IN0", "VOUT_0", "I_IN1", "VOUT_1", "I_IN2", "VOUT_2", "I_IN3", "VOUT_3",
                   "VIN_S0", "VOUT_S0", "VIN_S1", "VOUT_S1", "VIN_S2", "VOUT_S2",
                   "VIN_LIF", "VOUT_LIF", "V_EX", "V_INH", "VAH_bias"],
        "swmatrix_pins": SWMATRIX_PINS,
    },
    "power": {"VDD3V3": "V+", "VDD_AH": "V+"},
    "swmatrix": {"available": True, "EN": 0, "CLK": 1, "DATA": 2, "en_apply_level": 1, "t_half": 20e-6},
    "bias": {
        "VAH_bias": {"source": "dac", "channel": 0},
        "V_EX": {"source": "dac", "channel": 1},
        "V_INH": {"source": "dac", "channel": 2},
    },
    "dac": {"type": "mcp4728", "addr": 0x60, "scl": 14, "sda": 15, "vref": 3.3},
    "awg": {"W1": "inject", "W2": "VIN_S0"},
    "inject": {
        "I_IN0": {"R": 470e6}, "I_IN1": {"R": 470e6}, "I_IN2": {"R": 470e6}, "I_IN3": {"R": 470e6},
        "VIN_LIF": {"R": 1e8},
    },
    "loads": {
        "VOUT_0": {"R": 250e3, "v": 0.0}, "VOUT_1": {"R": 250e3, "v": 0.0},
        "VOUT_2": {"R": 250e3, "v": 0.0}, "VOUT_3": {"R": 250e3, "v": 0.0},
        "VOUT_S0": {"type": "thevenin", "R": 25e3, "v": 1.65},
        "VOUT_S1": {"type": "thevenin", "R": 25e3, "v": 1.65},
        "VOUT_S2": {"type": "thevenin", "R": 25e3, "v": 1.65},
    },
    "scope": {"1": "VOUT_0", "2": "VOUT_S0"},
    "logic": {"VOUT_0": 8, "VOUT_1": 9, "VOUT_2": 10, "VOUT_3": 11, "VOUT_LIF": 12},
    "neuron_v_mem": 1.28,       # voltaje típico de membrana AH al disparar (para el "cero" de corriente)
    "lif_v_in": 0.7,            # voltaje típico del nodo VIN_LIF mientras integra
    # pines observados a través de un buffer (seguidor) en la placa: la punta no carga el chip
    "buffered": ["VOUT_LIF"],
    "parasitics": {"c_pad": 2.2e-12, "g_pad": 0.53e-9, "c_board": 5e-12,
                   "c_board_pin": {"VIN_LIF": 0.5e-12, "VOUT_LIF": 1e-12},
                   "c_scope": 24e-12, "r_scope": 1e6, "c_logic": 5e-12, "r_logic": 1e6},
}


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict) and k not in ("inject", "loads", "logic", "bias"):
            _merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def _strip_comments(d):
    if isinstance(d, dict):
        return {k: _strip_comments(v) for k, v in d.items() if not str(k).startswith("_")}
    return d


def load_board(path: str | None = None) -> dict:
    """Valores por defecto + lo que diga el JSON (las claves que empiezan con '_' son comentarios)."""
    b = copy.deepcopy(DEFAULT_BOARD)
    if path:
        with open(path, encoding="utf-8") as f:
            _merge(b, _strip_comments(json.load(f)))
    return b


def awg_of(board, target: str):
    """Canal de AWG (0/1) que alimenta 'target' (pin o rol 'inject')."""
    for name, what in board["awg"].items():
        ch = 0 if name.upper() == "W1" else 1
        if what == target or (target in board["inject"] and what == "inject"):
            return ch
    return None


# ----------------------------------------------------------------------------------------
# Conversión corriente <-> voltaje en las interfaces
# ----------------------------------------------------------------------------------------
def inject_level(board, pin: str, current: float, v_node: float) -> float:
    """Voltaje de AWG que produce 'current' en 'pin' a través de R_inj (o VCCS)."""
    inj = board["inject"][pin]
    if inj.get("type", "resistor") == "vccs":
        return inj.get("v0", 0.0) + current / inj["gm"]
    return v_node + current * inj["R"]


def inject_current(board, pin: str, v_awg, v_node):
    inj = board["inject"][pin]
    if inj.get("type", "resistor") == "vccs":
        return inj["gm"] * (v_awg - inj.get("v0", 0.0))
    return (v_awg - v_node) / inj["R"]


def synapse_current(board, pin: str, v_scope, r_scope=None):
    """
    Corriente de salida de la sinapsis a partir del voltaje medido (+ = sale de la sinapsis).
    Con carga resistiva y la punta en el mismo nodo, la punta (1 MOhm) también se lleva corriente:
    I = (V - Vth)/R_L + V/R_scope.
    """
    ld = board["loads"].get(pin, {})
    if ld.get("type") == "tia":
        return (ld["v"] - v_scope) / ld["R"]
    i = (v_scope - ld.get("v", 0.0)) / ld["R"]
    if r_scope:
        i = i + v_scope / r_scope
    return i


# ----------------------------------------------------------------------------------------
# Fuentes de polarización
# ----------------------------------------------------------------------------------------
class MCP4728:
    """DAC I2C de 4 canales (12 bits). Comando Multi-Write (0b01000 DAC1 DAC0 UDAC), ref = VDD."""

    def __init__(self, dev, addr=0x60, scl=14, sda=15, vref=3.3, rate=100e3):
        self.dev, self.addr, self.vref = dev, addr, vref
        dev.i2c_setup(scl, sda, rate)
        self.values = [0.0] * 4

    def set(self, ch: int, volts: float):
        code = int(round(volts / self.vref * 4096))
        code = max(0, min(4095, code))
        b0 = 0x40 | ((ch & 3) << 1)          # UDAC=0: actualiza al terminar (LDAC a GND)
        b1 = (0 << 7) | (0 << 5) | (0 << 4) | ((code >> 8) & 0x0F)   # VREF=VDD, PD=00, G=x1
        b2 = code & 0xFF
        self.dev.i2c_write(self.addr, bytes([b0, b1, b2]))
        self.values[ch] = code / 4096 * self.vref
        return self.values[ch]


class BiasBank:
    def __init__(self, dev, board, ask):
        self.dev, self.board, self.ask = dev, board, ask
        self.values = {}
        self.dac = None
        if any(v["source"] == "dac" for v in board["bias"].values()):
            d = board["dac"]
            self.dac = MCP4728(dev, d["addr"], d["scl"], d["sda"], d["vref"])

    def set(self, name: str, value: float):
        src = self.board["bias"].get(name)
        if src is None:
            raise KeyError(f"{name} no está en board['bias']")
        lo, hi = self.board["chip"]["v_pin_min"], self.board["chip"]["v_pin_max"]
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} V fuera de [{lo}, {hi}] V")
        kind = src["source"]
        if kind == "dac":
            value = self.dac.set(src["channel"], value)
        elif kind == "awg":
            self.dev.awg_dc(src["channel"], value)
        elif kind in ("supply", "gnd"):
            fixed = self.board["chip"]["vdd"] if kind == "supply" else 0.0
            if abs(fixed - value) > 0.02:
                raise ValueError(f"{name} está conectado a {'VDD' if kind == 'supply' else 'GND'} "
                                 f"en la placa; no se puede poner en {value} V")
            value = fixed
        elif kind == "fixed":
            if abs(src.get("value", -99) - value) > 0.005:
                self.ask(f"Ajusta el trimmer de {name} a {value:.3f} V (mídelo con el multímetro)")
                src["value"] = value
        else:
            raise ValueError(f"fuente desconocida para {name}: {kind}")
        self.values[name] = value
        if hasattr(self.dev, "notify_bias"):
            self.dev.notify_bias(name, value)
        return value
