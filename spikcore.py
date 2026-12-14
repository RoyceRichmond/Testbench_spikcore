"""
spikcore.py - Modelo del ASIC Spikcore (MOSbius / SSCS Chipathon 2025, GF180MCU).

Lo que hay en el chip (designs/klayout/layout_top_level/top_level.spice):
  - 5 neuronas AH (Axon-Hillock):  entrada de corriente I_INk, salida de voltaje VOUT_k, bias VAH_bias
  - 6 sinapsis:                     entrada de voltaje VIN_Sk, salida de corriente VOUT_Sk,
                                    V_EX (fuerza excitatoria), V_INH (fuerza inhibitoria),
                                    v_ctrl (0 = excitatoria/fuente, 1 = inhibitoria/sumidero)
  - LIF_comp:                       VIN_LIF (corriente) -> VOUT_LIF
  - Matriz de conmutación 24x10 (MOSbius) + registro de 10 bits, en UNA cadena de 250 flip-flops:

        DATA -> [fila 1: FF1..FF10] -> [fila 2] -> ... -> [fila 24] -> [Q1..Q10 control sinapsis]
                 PIN[1]<->BUS[1..10]                     PIN[24]

    * Fila r, flip-flop k  -> transmisión PIN[r] <-> BUS[k]   (TG activa solo si EN=1 y Q=1)
    * Q6->sinapsis 0, Q5->1, Q4->2, Q3->3, Q2->4, Q1->5 (v_ctrl, NO depende de EN)
    * En_clk_din: con EN=0 pasan CLK y DATA (se puede desplazar) y todas las TG están abiertas;
      con EN=1 se congela el registro y se aplican las conexiones.
    * NO_ClkGen: CLK alto -> PHI_1 (maestro transparente); CLK bajo -> PHI_2 (esclavo). Un ciclo
      completo de CLK con DATA estable = un desplazamiento.
  Los BUS son internos: dos pines conectados al mismo bus quedan unidos dentro del chip.

OJO: el orden de PIN[1..24] sale del netlist del top del repositorio. La versión enviada al
padframe (M13) puede diferir (fila con TG bootstrapped / CLK_TG, LIF en PIN11-12): verifícalo
y ajústalo en board.json ("swmatrix_pins").
"""
from __future__ import annotations

import time

import numpy as np

SWMATRIX_PINS = [
    "VOUT_0", "I_IN0", "VOUT_1", "I_IN1", "VOUT_2", "I_IN2", "VOUT_3", "I_IN3", "VOUT_4", "I_IN4",
    "PIN11", "PIN12",
    "VOUT_S0", "VIN_S0", "VOUT_S1", "VIN_S1", "VOUT_S2", "VIN_S2",
    "VOUT_S3", "VIN_S3", "VOUT_S4", "VIN_S4", "VOUT_S5", "VIN_S5",
]
N_BUS = 10
N_CTRL = 10
SYN_CTRL_Q = {0: 6, 1: 5, 2: 4, 3: 3, 4: 2, 5: 1}          # sinapsis -> Q[n] del registro final

# nombres del netlist del top -> nombres de pad del README del repo
NETLIST_TO_PAD = {
    **{f"I_in_AH_{k}": f"I_IN{k}" for k in range(5)},
    **{f"vout_AH_{k}": f"VOUT_{k}" for k in range(5)},
    **{f"v_in_synp_{k}": f"VIN_S{k}" for k in range(6)},
    **{f"vout_synp_{k}": f"VOUT_S{k}" for k in range(6)},
    "ve": "V_EX", "vi": "V_INH", "vbias_AH": "VAH_bias", "D_in": "DATA", "clk": "CLK", "enable": "EN",
}


class SwitchMatrixConfig:
    """
    Configuración de la matriz + bits de control de sinapsis.

        cfg = SwitchMatrixConfig()
        cfg.net("syn0_a_n0", "VOUT_S0", "I_IN0")     # asigna un bus libre
        cfg.connect(5, "VIN_S0", "VIN_S1")           # bus explícito (1..10)
        cfg.synapse(0, "exc")
        bits = cfg.shift_sequence()                  # lo que se envía por DATA, en orden
    """

    def __init__(self, pins=None, n_bus: int = N_BUS, n_ctrl: int = N_CTRL, syn_ctrl_q=None):
        self.pins = list(pins or SWMATRIX_PINS)
        self.n_bus = n_bus
        self.n_ctrl = n_ctrl
        self.syn_ctrl_q = dict(syn_ctrl_q or SYN_CTRL_Q)
        self.sw = np.zeros((len(self.pins), n_bus), dtype=bool)   # [pin, bus]
        self.ctrl = np.zeros(n_ctrl, dtype=bool)                   # Q1..Q10
        self.names = {}

    @property
    def chain_length(self) -> int:
        return len(self.pins) * self.n_bus + self.n_ctrl

    def _pin(self, name):
        try:
            return self.pins.index(name)
        except ValueError:
            raise KeyError(f"{name} no está en la matriz de conmutación ({', '.join(self.pins)})")

    def connect(self, bus: int, *pins):
        if not 1 <= bus <= self.n_bus:
            raise ValueError(f"bus {bus} fuera de 1..{self.n_bus}")
        for p in pins:
            self.sw[self._pin(p), bus - 1] = True
        return self

    def free_bus(self) -> int:
        for b in range(self.n_bus):
            if not self.sw[:, b].any():
                return b + 1
        raise RuntimeError("No quedan buses libres")

    def net(self, name: str, *pins):
        """Une los pines indicados en un bus libre (nombre solo para documentar)."""
        b = self.free_bus()
        self.connect(b, *pins)
        self.names[b] = name
        return b

    def synapse(self, k: int, mode: str):
        q = self.syn_ctrl_q[k]
        self.ctrl[q - 1] = (mode.lower().startswith("inh"))
        return self

    def clear(self):
        self.sw[:] = False
        self.ctrl[:] = False
        self.names.clear()
        return self

    # ---- bits ----
    def chain_bits(self) -> np.ndarray:
        """Valor deseado en cada posición de la cadena (índice 0 = primer FF tras DATA)."""
        return np.concatenate([self.sw.reshape(-1), self.ctrl]).astype(np.uint8)

    def shift_sequence(self) -> np.ndarray:
        """Orden de envío por DATA: el primer bit enviado termina en el último flip-flop."""
        return self.chain_bits()[::-1].copy()

    @classmethod
    def from_chain_bits(cls, bits, pins=None, n_bus=N_BUS, n_ctrl=N_CTRL):
        c = cls(pins, n_bus, n_ctrl)
        b = np.asarray(bits, dtype=bool)
        c.sw[:] = b[:len(c.pins) * n_bus].reshape(len(c.pins), n_bus)
        c.ctrl[:] = b[len(c.pins) * n_bus:]
        return c

    def nets(self) -> list[set]:
        """Conjuntos de pines unidos (por buses compartidos)."""
        parent = list(range(len(self.pins)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for b in range(self.n_bus):
            idx = np.flatnonzero(self.sw[:, b])
            for i in idx[1:]:
                parent[find(i)] = find(idx[0])
        groups = {}
        for i in range(len(self.pins)):
            if self.sw[i].any():
                groups.setdefault(find(i), set()).add(self.pins[i])
        return [g for g in groups.values() if len(g) > 1]

    def synapse_modes(self) -> dict:
        return {k: ("inh" if self.ctrl[q - 1] else "exc") for k, q in self.syn_ctrl_q.items()}

    def describe(self) -> str:
        lines = []
        for b in range(self.n_bus):
            on = [self.pins[i] for i in np.flatnonzero(self.sw[:, b])]
            if on:
                nm = f" ({self.names[b + 1]})" if (b + 1) in self.names else ""
                lines.append(f"  BUS{b + 1}{nm}: " + " <-> ".join(on))
        lines.append("  sinapsis: " + ", ".join(f"S{k}={m}" for k, m in self.synapse_modes().items()))
        return "\n".join(lines) if lines else "  (todo abierto)"

    # ---- exportes para simular la misma programación ----
    def to_csv(self, path):
        """Formato de data_swmatrix*.csv del repo del switch matrix: 24 filas x 10 columnas (+ fila de control)."""
        with open(path, "w") as f:
            for i, p in enumerate(self.pins):
                f.write(",".join(str(int(x)) for x in self.sw[i]) + f"  # {p}\n")
            f.write(",".join(str(int(x)) for x in self.ctrl) + "  # Q1..Q10 (control de sinapsis)\n")

    def to_ngspice_sources(self, prefix: str, tbit: float = 1e-6):
        """
        Escribe <prefix>_data.txt, <prefix>_clk.txt y <prefix>_en.txt para d_source de ngspice
        (mismo esquema que testbenches/data_source/generate_data_clock_files.py del repo,
        incluyendo EN: 0 durante el desplazamiento y 1 al final).
        """
        seq = self.shift_sequence()
        t = 0.0
        with open(prefix + "_clk.txt", "w") as fc, open(prefix + "_data.txt", "w") as fd, \
                open(prefix + "_en.txt", "w") as fe:
            fe.write(f"{0.0:.12e} 0s\n")
            fc.write(f"{0.0:.12e} 0s\n")
            for b in seq:
                fd.write(f"{t:.12e} {int(b)}s\n")
                fc.write(f"{t + tbit / 4:.12e} 1s\n")
                fc.write(f"{t + 3 * tbit / 4:.12e} 0s\n")
                t += tbit
            fd.write(f"{t:.12e} 0s\n")
            fe.write(f"{t + tbit:.12e} 1s\n")
        return t + tbit


class DigitalPins:
    def __init__(self, en: int, clk: int, data: int, en_apply_level: int = 1):
        self.en, self.clk, self.data = en, clk, data
        self.en_apply = en_apply_level
        self.mask = (1 << en) | (1 << clk) | (1 << data)

    def word(self, en, clk, data):
        return (en << self.en) | (clk << self.clk) | (data << self.data)


def program_switch_matrix(dev, cfg: SwitchMatrixConfig, pins: DigitalPins, t_half: float = 20e-6,
                          verbose: bool = True):
    """
    Carga la cadena completa por EN/CLK/DATA con E/S digital estática del AD3.
    Secuencia: EN=0 (TG abiertas, desplazamiento habilitado) -> por cada bit: DATA, CLK=1, CLK=0
               -> DATA=0 -> EN=1 (se aplican las conexiones y se congela el registro).
    Cada escritura por USB tarda ~0.1-1 ms, así que 250 bits toman ~0.2-0.8 s.
    """
    seq = cfg.shift_sequence()
    en_shift = 1 - pins.en_apply
    w = pins.word
    t0 = time.time()
    dev.dio_write(pins.mask, w(en_shift, 0, 0))
    _wait(t_half)
    for b in seq:
        dev.dio_write(pins.mask, w(en_shift, 0, int(b)))
        _wait(t_half)
        dev.dio_write(pins.mask, w(en_shift, 1, int(b)))
        _wait(t_half)
        dev.dio_write(pins.mask, w(en_shift, 0, int(b)))
        _wait(t_half)
    dev.dio_write(pins.mask, w(en_shift, 0, 0))
    _wait(t_half)
    dev.dio_write(pins.mask, w(pins.en_apply, 0, 0))
    if verbose:
        print(f"[SW] {len(seq)} bits cargados en {time.time() - t0:.2f} s; EN={pins.en_apply}\n{cfg.describe()}")


def _wait(t):
    if t >= 1e-3:
        time.sleep(t)


class ChainModel:
    """
    Modelo de comportamiento de la cadena (lo usa el gemelo para verificar la programación).
    Implementa: Data_in = D & ~EN, clock = CLK & ~EN; desplazamiento en el flanco de bajada
    del reloj compuerteado (fin de PHI_1 -> el maestro retiene, PHI_2 -> el esclavo copia).
    """

    def __init__(self, pins: DigitalPins, length: int):
        self.p = pins
        self.q = np.zeros(length, dtype=bool)
        self.prev_gclk = 0
        self.en = 0

    def update(self, dio_value: int):
        en = (dio_value >> self.p.en) & 1
        clk = (dio_value >> self.p.clk) & 1
        d = (dio_value >> self.p.data) & 1
        # En_clk_din: and2(not(enable), x)
        gclk = clk & (1 - en)
        din = d & (1 - en)
        if self.prev_gclk == 1 and gclk == 0:          # flanco de bajada del reloj compuerteado
            self.q[1:] = self.q[:-1].copy()
            self.q[0] = bool(din)
        self.prev_gclk = gclk
        self.en = en

    def applied(self) -> bool:
        return self.en == self.p.en_apply
