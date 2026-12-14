"""
ad3.py - Driver del Digilent Analog Discovery 3 sobre el WaveForms SDK (ctypes).

Recursos que usa el testbench del Spikcore:
  - Fuente V+ (0.5-5 V)              -> VDD3V3 del chip (y VDD_AH si comparte riel)
  - AWG W1 / W2 (+-5 V, 14 bits)     -> inyección de corriente (vía R o VCCS) y spikes de voltaje
  - Osciloscopio 1+/2+ (14 bits)     -> salidas de neuronas / sinapsis (1 MOhm || 24 pF)
  - DIO 0..15 (3.3 V LVCMOS)         -> EN/CLK/DATA de la matriz de conmutación, analizador lógico
                                        para trenes de spikes, I2C para un DAC de polarización
Requiere WaveForms instalado (trae dwf.dll / libdwf.so / dwf.framework).
"""
from __future__ import annotations

import sys
import time
import ctypes
from ctypes import (c_int, c_uint, c_double, c_ubyte, byref, sizeof,
                    create_string_buffer)

import numpy as np

# ----------------------------------------------------------------------------------------
# Constantes del WaveForms SDK (mismos valores que dwfconstants.py)
# ----------------------------------------------------------------------------------------
hdwfNone = 0
DwfParamOnClose = 4            # 0 = seguir corriendo, 1 = detener, 2 = apagar

AnalogOutNodeCarrier = 0
funcDC, funcSine, funcSquare, funcTriangle = 0, 1, 2, 3
funcRampUp, funcRampDown, funcNoise, funcPulse = 4, 5, 6, 7
funcCustom = 30

trigsrcNone = 0
trigsrcPC = 1
trigsrcDetectorAnalogIn = 2
trigsrcAnalogOut1 = 7          # AnalogOut2 = 8

DwfStateReady, DwfStateArmed, DwfStateDone = 0, 1, 2
DwfStateTriggered, DwfStateConfig, DwfStatePrefill = 3, 4, 5
DwfStateWait = 7

acqmodeSingle = 0
acqmodeRecord = 3
filterDecimate, filterAverage = 0, 1
trigtypeEdge = 0
DwfTriggerSlopeRise, DwfTriggerSlopeFall = 0, 1
DwfAnalogOutIdleDisable, DwfAnalogOutIdleOffset, DwfAnalogOutIdleInitial = 0, 1, 2
DwfDigitalInSampleModeSimple = 0


class DwfError(RuntimeError):
    pass


def _load_dwf():
    if sys.platform.startswith("win"):
        return ctypes.cdll.dwf
    if sys.platform.startswith("darwin"):
        return ctypes.cdll.LoadLibrary("/Library/Frameworks/dwf.framework/dwf")
    return ctypes.cdll.LoadLibrary("libdwf.so")


def _per_channel(value, channels):
    """Acepta un escalar o un dict/lista por canal y devuelve dict {canal: valor}."""
    if isinstance(value, dict):
        return {ch: value[ch] for ch in channels}
    if isinstance(value, (list, tuple)):
        return {ch: value[i] for i, ch in enumerate(channels)}
    return {ch: value for ch in channels}


# ----------------------------------------------------------------------------------------
# Driver real
# ----------------------------------------------------------------------------------------
def pulse_samples(period: float, width: float, n_max: int, max_rate: float = 100e6,
                  delay: float = 0.0) -> int:
    """Muestras por periodo: >= 25 muestras en el rasgo más corto (ancho, tiempo bajo o retardo)."""
    feats = [width, period - width] + ([delay] if delay > 0 else [])
    n = int(np.ceil(25 * period / max(min(feats), 1e-12)))
    n = max(n, 64)
    n = min(n, n_max, int(max_rate * period))
    return max(n, 2)


def pulse_period_wave(v_low, v_high, delay, width, period, n):
    """Un periodo de PULSE(v_low v_high delay - - width period) muestreado en n puntos."""
    t = np.arange(n) * period / n
    ph = np.mod(t - delay, period)
    return np.where(ph < width, v_high, v_low).astype(float)


class AD3:
    """
    Uso:
        with AD3(v_limits=(-0.3, 3.6)) as dev:
            dev.supply_set(vplus=3.3)
            dev.awg_dc(0, 1.2)
            t, data = dev.scope_capture(fs=200e3, duration=0.5, channels=(0, 1))

    v_limits: rango permitido para CUALQUIER voltaje aplicado a pines del ASIC (AWG y fuentes).
    Si se pide algo fuera de rango se lanza ValueError (no se recorta en silencio).
    """

    def __init__(self, device_index: int = -1, config_index: int | None = None,
                 v_limits=(-0.3, 3.6), verbose: bool = True):
        self.dwf = _load_dwf()
        self.hdwf = c_int(hdwfNone)
        self.device_index = device_index
        self.config_index = config_index
        self.v_min, self.v_max = v_limits
        self.verbose = verbose
        self._io_map = None
        self._scope_settled = False

    # ---------------- gestión del dispositivo ----------------
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def last_error(self) -> str:
        buf = create_string_buffer(512)
        self.dwf.FDwfGetLastErrorMsg(buf)
        return buf.value.decode(errors="replace").strip()

    def _ok(self, ret, what):
        if not ret:
            raise DwfError(f"{what} falló: {self.last_error()}")

    def list_devices(self):
        n = c_int()
        self.dwf.FDwfEnum(c_int(0), byref(n))
        out = []
        for i in range(n.value):
            name, sn = create_string_buffer(64), create_string_buffer(16)
            self.dwf.FDwfEnumDeviceName(c_int(i), name)
            self.dwf.FDwfEnumSN(c_int(i), sn)
            out.append((i, name.value.decode(), sn.value.decode()))
        return out

    def open(self):
        # Si el script muere sin cerrar, el SDK detiene los instrumentos.
        self.dwf.FDwfParamSet(c_int(DwfParamOnClose), c_int(1))
        if self.config_index is None:
            self.dwf.FDwfDeviceOpen(c_int(self.device_index), byref(self.hdwf))
        else:
            self.dwf.FDwfDeviceConfigOpen(c_int(self.device_index), c_int(self.config_index),
                                          byref(self.hdwf))
        if self.hdwf.value == hdwfNone:
            raise DwfError("No se pudo abrir el Analog Discovery 3 "
                           f"(¿WaveForms abierto usando el equipo?): {self.last_error()}")
        # Solo se aplica la configuración cuando llamamos a *Configure (más rápido y determinista)
        self.dwf.FDwfDeviceAutoConfigureSet(self.hdwf, c_int(0))

        bmin, bmax = c_int(), c_int()
        self.dwf.FDwfAnalogInBufferSizeInfo(self.hdwf, byref(bmin), byref(bmax))
        self.scope_buffer_max = bmax.value
        fmin, fmax = c_double(), c_double()
        self.dwf.FDwfAnalogInFrequencyInfo(self.hdwf, byref(fmin), byref(fmax))
        self.scope_fmax = fmax.value
        nch = c_int()
        self.dwf.FDwfAnalogInChannelCount(self.hdwf, byref(nch))
        self.scope_channels = nch.value

        self.dwf.FDwfAnalogOutReset(self.hdwf, c_int(-1))
        self.dwf.FDwfAnalogOutConfigure(self.hdwf, c_int(-1), c_int(0))
        self._map_analog_io()
        if self.verbose:
            print(f"[AD3] abierto. Buffer scope = {self.scope_buffer_max} muestras/canal, "
                  f"fs máx = {self.scope_fmax/1e6:.0f} MS/s")
        return self

    def close(self):
        if self.hdwf.value == hdwfNone:
            return
        try:
            # Orden seguro: primero señales, luego alimentación (evita alimentar el chip
            # por los diodos ESD de los pines de entrada).
            self.awg_off()
            self.dio_release()
            self.supplies_off()
        finally:
            self.dwf.FDwfDeviceClose(self.hdwf)
            self.hdwf = c_int(hdwfNone)
            if self.verbose:
                print("[AD3] cerrado (salidas y fuentes apagadas).")

    def set_awg_limits(self, ch: int, vmin: float, vmax: float):
        """Límites propios de un AWG (p. ej. si maneja una R de 1 GOhm y no un pin directo)."""
        self.awg_limits = getattr(self, "awg_limits", {})
        self.awg_limits[ch] = (vmin, vmax)

    def _check_v(self, vmin, vmax, what):
        lim = getattr(self, "awg_limits", {})
        for ch, (lo, hi) in lim.items():
            if what.startswith(f"W{ch+1}"):
                if vmin < lo - 1e-9 or vmax > hi + 1e-9:
                    raise ValueError(f"{what}: [{vmin:.3f}, {vmax:.3f}] V fuera de [{lo}, {hi}] V")
                return
        if vmin < self.v_min - 1e-9 or vmax > self.v_max + 1e-9:
            raise ValueError(f"{what}: rango [{vmin:.3f}, {vmax:.3f}] V fuera del límite "
                             f"seguro [{self.v_min}, {self.v_max}] V del ASIC")

    # ---------------- fuentes de usuario (V+ / V-) ----------------
    def _map_analog_io(self):
        """Busca por nombre los canales V+/V- y sus nodos Enable/Voltage."""
        mapping = {"V+": (0, 0, 1), "V-": (1, 0, 1)}  # por defecto (igual que AD2)
        n = c_int()
        self.dwf.FDwfAnalogIOChannelCount(self.hdwf, byref(n))
        for ch in range(n.value):
            name, label = create_string_buffer(32), create_string_buffer(16)
            self.dwf.FDwfAnalogIOChannelName(self.hdwf, c_int(ch), name, label)
            lab = label.value.decode()
            key = "V+" if lab == "V+" else "V-" if lab == "V-" else None
            if key is None:
                continue
            nn = c_int()
            self.dwf.FDwfAnalogIOChannelInfo(self.hdwf, c_int(ch), byref(nn))
            en = vo = None
            for nd in range(nn.value):
                nname, unit = create_string_buffer(32), create_string_buffer(16)
                self.dwf.FDwfAnalogIOChannelNodeName(self.hdwf, c_int(ch), c_int(nd), nname, unit)
                s = nname.value.decode().lower()
                if s.startswith("enable"):
                    en = nd
                elif s.startswith("voltage"):
                    vo = nd
            if en is not None and vo is not None:
                mapping[key] = (ch, en, vo)
        self._io_map = mapping

    def supply_set(self, vplus: float | None = None, vminus: float | None = None):
        """Enciende V+ (y opcionalmente V-). En GF180 típico VDD = 3.3 V (o 5 V)."""
        h = self.hdwf
        if vplus is not None:
            self._check_v(0, vplus, "V+")
            ch, en, vo = self._io_map["V+"]
            self.dwf.FDwfAnalogIOChannelNodeSet(h, c_int(ch), c_int(vo), c_double(vplus))
            self.dwf.FDwfAnalogIOChannelNodeSet(h, c_int(ch), c_int(en), c_double(1))
        if vminus is not None:
            ch, en, vo = self._io_map["V-"]
            self.dwf.FDwfAnalogIOChannelNodeSet(h, c_int(ch), c_int(vo), c_double(vminus))
            self.dwf.FDwfAnalogIOChannelNodeSet(h, c_int(ch), c_int(en), c_double(1))
        self.dwf.FDwfAnalogIOEnableSet(h, c_int(1))
        self._ok(self.dwf.FDwfAnalogIOConfigure(h), "AnalogIOConfigure")

    def supplies_off(self):
        h = self.hdwf
        for key in ("V+", "V-"):
            ch, en, _ = self._io_map[key]
            self.dwf.FDwfAnalogIOChannelNodeSet(h, c_int(ch), c_int(en), c_double(0))
        self.dwf.FDwfAnalogIOEnableSet(h, c_int(0))
        self.dwf.FDwfAnalogIOConfigure(h)

    def read_analog_io(self) -> dict:
        """Lee todos los monitores disponibles (USB, aux, temperatura...)."""
        h = self.hdwf
        self.dwf.FDwfAnalogIOStatus(h)
        n, out = c_int(), {}
        self.dwf.FDwfAnalogIOChannelCount(h, byref(n))
        for ch in range(n.value):
            name, label = create_string_buffer(32), create_string_buffer(16)
            self.dwf.FDwfAnalogIOChannelName(h, c_int(ch), name, label)
            nn = c_int()
            self.dwf.FDwfAnalogIOChannelInfo(h, c_int(ch), byref(nn))
            for nd in range(nn.value):
                nname, unit = create_string_buffer(32), create_string_buffer(16)
                self.dwf.FDwfAnalogIOChannelNodeName(h, c_int(ch), c_int(nd), nname, unit)
                val = c_double()
                if self.dwf.FDwfAnalogIOChannelNodeStatus(h, c_int(ch), c_int(nd), byref(val)):
                    out[f"{name.value.decode()}.{nname.value.decode()} [{unit.value.decode()}]"] = val.value
        return out

    # ---------------- generador (AWG / DACs) ----------------
    def _awg_base(self, ch, func, offset, amplitude=0.0, freq=1e3, symmetry=50.0,
                  run_s=0.0, repeat=0, trigger=trigsrcNone, idle=DwfAnalogOutIdleOffset):
        h, c, nd = self.hdwf, c_int(ch), c_int(AnalogOutNodeCarrier)
        self.dwf.FDwfAnalogOutNodeEnableSet(h, c, nd, c_int(1))
        self.dwf.FDwfAnalogOutNodeFunctionSet(h, c, nd, c_ubyte(func))
        self.dwf.FDwfAnalogOutNodeFrequencySet(h, c, nd, c_double(freq))
        self.dwf.FDwfAnalogOutNodeAmplitudeSet(h, c, nd, c_double(amplitude))
        self.dwf.FDwfAnalogOutNodeOffsetSet(h, c, nd, c_double(offset))
        self.dwf.FDwfAnalogOutNodeSymmetrySet(h, c, nd, c_double(symmetry))
        self.dwf.FDwfAnalogOutRunSet(h, c, c_double(run_s))       # 0 = continuo
        self.dwf.FDwfAnalogOutWaitSet(h, c, c_double(0))
        self.dwf.FDwfAnalogOutRepeatSet(h, c, c_int(repeat))       # 0 = infinito
        self.dwf.FDwfAnalogOutTriggerSourceSet(h, c, c_ubyte(trigger))
        self.dwf.FDwfAnalogOutIdleSet(h, c, c_int(idle))

    def awg_start(self, ch: int):
        self._ok(self.dwf.FDwfAnalogOutConfigure(self.hdwf, c_int(ch), c_int(1)), "AnalogOutConfigure")

    def awg_dc(self, ch: int, v: float, start: bool = True):
        self._check_v(v, v, f"W{ch+1} DC")
        self._awg_base(ch, funcDC, offset=v)
        if start:
            self.awg_start(ch)

    def awg_square(self, ch: int, v_low: float, v_high: float, freq: float,
                   duty_pct: float = 50.0, start: bool = True):
        """Pulso/cuadrada entre v_low y v_high (equivalente al AFG3251C en modo PULS)."""
        self._check_v(min(v_low, v_high), max(v_low, v_high), f"W{ch+1} cuadrada")
        self._awg_base(ch, funcSquare, offset=(v_high + v_low) / 2,
                       amplitude=(v_high - v_low) / 2, freq=freq, symmetry=duty_pct)
        if start:
            self.awg_start(ch)

    def awg_arbitrary(self, ch: int, samples_v, sample_rate: float, repeat: int = 1,
                      start: bool = True):
        """
        Reproduce un vector de voltajes (en V) a 'sample_rate'. repeat=1 -> una sola vez.
        Al terminar, la salida se queda en el PRIMER valor del vector (idle = initial),
        así que conviene que el vector empiece y termine en el nivel de reposo.
        Límite: buffer de portadora del AD3 (16 Ki muestras en la configuración por defecto).
        """
        v = np.asarray(samples_v, dtype=float)
        self._check_v(v.min(), v.max(), f"W{ch+1} arbitraria")
        h, c, nd = self.hdwf, c_int(ch), c_int(AnalogOutNodeCarrier)
        nmin, nmax = c_int(), c_int()
        self.dwf.FDwfAnalogOutNodeDataInfo(h, c, nd, byref(nmin), byref(nmax))
        if len(v) > nmax.value:
            raise ValueError(f"El estímulo tiene {len(v)} muestras; el AWG admite {nmax.value}. "
                             "Baja sample_rate o acorta el estímulo.")
        vmin, vmax = v.min(), v.max()
        offset = (vmax + vmin) / 2
        amp = max((vmax - vmin) / 2, 1e-6)
        norm = (v - offset) / amp
        self._awg_base(ch, funcCustom, offset=offset, amplitude=amp,
                       freq=sample_rate / len(v), run_s=len(v) / sample_rate,
                       repeat=repeat, idle=DwfAnalogOutIdleInitial)
        buf = (c_double * len(norm))(*norm)
        self.dwf.FDwfAnalogOutNodeDataSet(h, c, nd, buf, c_int(len(norm)))
        if start:
            self.awg_start(ch)

    def awg_pulse(self, ch: int, v_low: float, v_high: float, delay: float, width: float,
                  period: float, start: bool = True, n_max: int | None = None):
        """
        Equivalente a PULSE(v_low v_high delay tr tf width period) de SPICE (tr/tf los limita
        el AWG, ~35 ns). Se arma un periodo como forma arbitraria y se repite indefinidamente.
        """
        self._check_v(min(v_low, v_high), max(v_low, v_high), f"W{ch+1} pulso")
        h, c, nd = self.hdwf, c_int(ch), c_int(AnalogOutNodeCarrier)
        nmin, nmax = c_int(), c_int()
        self.dwf.FDwfAnalogOutNodeDataInfo(h, c, nd, byref(nmin), byref(nmax))
        n = pulse_samples(period, width, n_max or nmax.value, delay=delay % period)
        wave = pulse_period_wave(v_low, v_high, delay, width, period, n)
        offset, amp = (v_high + v_low) / 2, max(abs(v_high - v_low) / 2, 1e-6)
        norm = (wave - offset) / amp
        self._awg_base(ch, funcCustom, offset=offset, amplitude=amp, freq=1.0 / period,
                       idle=DwfAnalogOutIdleInitial)
        buf = (c_double * n)(*norm)
        self.dwf.FDwfAnalogOutNodeDataSet(h, c, nd, buf, c_int(n))
        if start:
            self.awg_start(ch)

    def awg_off(self, ch: int = -1):
        h = self.hdwf
        chans = range(2) if ch == -1 else [ch]
        for c in chans:
            # primero DC 0 V, luego deshabilitar
            self._awg_base(c, funcDC, offset=0.0)
            self.dwf.FDwfAnalogOutConfigure(h, c_int(c), c_int(1))
            self.dwf.FDwfAnalogOutNodeEnableSet(h, c_int(c), c_int(AnalogOutNodeCarrier), c_int(0))
            self.dwf.FDwfAnalogOutConfigure(h, c_int(c), c_int(0))

    # ---------------- E/S digital ----------------
    def dio_write(self, mask: int, value: int):
        """Maneja los pines de 'mask' con 'value' sin tocar los demás pines de salida."""
        h = self.hdwf
        self._dio_oe = getattr(self, "_dio_oe", 0) | mask
        self._dio_val = (getattr(self, "_dio_val", 0) & ~mask) | (value & mask)
        self.dio_events = getattr(self, "dio_events", 0) + 1
        self.dwf.FDwfDigitalIOOutputEnableSet(h, c_uint(self._dio_oe))
        self.dwf.FDwfDigitalIOOutputSet(h, c_uint(self._dio_val))
        self._ok(self.dwf.FDwfDigitalIOConfigure(h), "DigitalIOConfigure")

    def dio_read(self) -> int:
        v = c_uint()
        self.dwf.FDwfDigitalIOStatus(self.hdwf)
        self.dwf.FDwfDigitalIOInputStatus(self.hdwf, byref(v))
        return v.value

    def dio_release(self):
        self._dio_oe, self._dio_val = 0, 0
        self.dwf.FDwfDigitalIOOutputEnableSet(self.hdwf, c_uint(0))
        self.dwf.FDwfDigitalIOConfigure(self.hdwf)

    # ---------------- I2C (para un DAC de polarización, p. ej. MCP4728) ----------------
    def i2c_setup(self, scl: int, sda: int, rate_hz: float = 100e3):
        h = self.hdwf
        self.dwf.FDwfDigitalI2cRateSet(h, c_double(rate_hz))
        self.dwf.FDwfDigitalI2cSclSet(h, c_int(scl))
        self.dwf.FDwfDigitalI2cSdaSet(h, c_int(sda))
        free = c_int()
        self.dwf.FDwfDigitalI2cClear(h, byref(free))
        if free.value == 0:
            raise DwfError("Bus I2C ocupado (SCL/SDA en bajo): revisa pull-ups (2.2-10 kOhm a 3.3 V)")

    def i2c_write(self, addr7: int, data: bytes):
        nak = c_int()
        buf = (c_ubyte * len(data))(*data)
        self.dwf.FDwfDigitalI2cWrite(self.hdwf, c_ubyte((addr7 << 1) & 0xFE), buf, c_int(len(data)), byref(nak))
        if nak.value != 0:
            raise DwfError(f"I2C: el dispositivo 0x{addr7:02X} no respondió (NAK en byte {nak.value})")

    # ---------------- osciloscopio ----------------
    def scope_capture(self, fs: float, duration: float | None = None, n_samples: int | None = None,
                      channels=(0, 1), ranges=5.0, offsets=0.0, trigger: dict | None = None,
                      pre_trigger: float = 0.0, timeout: float | None = None):
        """
        Captura 'channels' (0 = canal 1, 1 = canal 2).
        ranges: escala completa pico-pico en V (AD3: 5 V -> offset ±2.5 V, o 50 V).
        offsets: voltaje del centro de pantalla (para 0..3.3 V usa rango 5 V y offset 1.65 V).
        trigger:
            None                                   -> arranca inmediatamente
            {"source": "awg", "channel": 0}        -> arma el scope y ARRANCA el AWG indicado
                                                      (estímulo y captura sincronizados)
            {"source": "level", "channel": 0, "level": 1.6, "slope": "rise", "auto": 1.0}
        pre_trigger: fracción de la captura antes del trigger (0..1).
        Si n_samples supera el buffer del AD3 se usa modo record (streaming por USB).
        Devuelve (t, {canal: np.ndarray}).
        """
        n_samples, fs, record, awg_to_start, pre_trigger = self._scope_prepare(
            fs, duration, n_samples, channels, ranges, offsets, trigger, pre_trigger)
        T = n_samples / fs
        if timeout is None:
            timeout = T * 3 + 5
        if awg_to_start is not None:
            time.sleep(0.01)   # deja que el scope quede armado
            self.awg_start(awg_to_start)
        channels = tuple(channels)
        if record:
            data = self._acquire_record(channels, n_samples, timeout)
        else:
            data = self._acquire_single(channels, n_samples, timeout)
        self.dwf.FDwfAnalogInConfigure(self.hdwf, c_int(0), c_int(0))
        t = np.arange(n_samples) / fs - pre_trigger * T
        return t, data

    def _scope_prepare(self, fs, duration=None, n_samples=None, channels=(0, 1), ranges=5.0,
                       offsets=0.0, trigger=None, pre_trigger=0.0):
        """Configura y ARMA el osciloscopio. Devuelve (n, fs_real, record, awg_a_arrancar, pre)."""
        if n_samples is None:
            n_samples = int(round(duration * fs))
        h = self.hdwf
        channels = tuple(channels)
        rng = _per_channel(ranges, channels)
        off = _per_channel(offsets, channels)
        record = n_samples > self.scope_buffer_max

        for ch in range(self.scope_channels):
            en = ch in channels
            self.dwf.FDwfAnalogInChannelEnableSet(h, c_int(ch), c_int(int(en)))
            if en:
                self.dwf.FDwfAnalogInChannelRangeSet(h, c_int(ch), c_double(rng[ch]))
                self.dwf.FDwfAnalogInChannelOffsetSet(h, c_int(ch), c_double(off[ch]))
                self.dwf.FDwfAnalogInChannelFilterSet(h, c_int(ch), c_int(filterAverage))
        self.dwf.FDwfAnalogInFrequencySet(h, c_double(fs))
        fs_real = c_double()
        self.dwf.FDwfAnalogInFrequencyGet(h, byref(fs_real))
        fs = fs_real.value
        self._fs_scope = fs

        if record:
            self.dwf.FDwfAnalogInAcquisitionModeSet(h, c_int(acqmodeRecord))
            self.dwf.FDwfAnalogInRecordLengthSet(h, c_double(n_samples / fs))
        else:
            self.dwf.FDwfAnalogInAcquisitionModeSet(h, c_int(acqmodeSingle))
            self.dwf.FDwfAnalogInBufferSizeSet(h, c_int(n_samples))

        awg_to_start = None
        if trigger is None:
            self.dwf.FDwfAnalogInTriggerSourceSet(h, c_ubyte(trigsrcNone))
            pre_trigger = 0.0
        elif trigger["source"] == "awg":
            ch_awg = trigger.get("channel", 0)
            if not trigger.get("_no_start"):
                awg_to_start = ch_awg
            self.dwf.FDwfAnalogInTriggerSourceSet(h, c_ubyte(trigsrcAnalogOut1 + ch_awg))
            self.dwf.FDwfAnalogInTriggerAutoTimeoutSet(h, c_double(0))
        elif trigger["source"] == "level":
            self.dwf.FDwfAnalogInTriggerSourceSet(h, c_ubyte(trigsrcDetectorAnalogIn))
            self.dwf.FDwfAnalogInTriggerAutoTimeoutSet(h, c_double(trigger.get("auto", 0)))
            self.dwf.FDwfAnalogInTriggerChannelSet(h, c_int(trigger.get("channel", 0)))
            self.dwf.FDwfAnalogInTriggerTypeSet(h, c_int(trigtypeEdge))
            self.dwf.FDwfAnalogInTriggerLevelSet(h, c_double(trigger["level"]))
            slope = DwfTriggerSlopeFall if trigger.get("slope", "rise") == "fall" else DwfTriggerSlopeRise
            self.dwf.FDwfAnalogInTriggerConditionSet(h, c_int(slope))
        else:
            raise ValueError(f"trigger desconocido: {trigger}")

        T = n_samples / fs
        if record:
            # modo record: posición = inicio del registro relativo al trigger (negativo = antes)
            self.dwf.FDwfAnalogInTriggerPositionSet(h, c_double(-pre_trigger * T))
        else:
            # modo single: posición = instante del trigger relativo al centro del buffer
            self.dwf.FDwfAnalogInTriggerPositionSet(h, c_double((0.5 - pre_trigger) * T))

        self._ok(self.dwf.FDwfAnalogInConfigure(h, c_int(1), c_int(0)), "AnalogInConfigure")
        if not self._scope_settled:      # la primera vez el offset tarda ~2 s en asentarse
            time.sleep(2.0)
            self._scope_settled = True
        self._ok(self.dwf.FDwfAnalogInConfigure(h, c_int(0), c_int(1)), "AnalogInConfigure(start)")
        return n_samples, fs, record, awg_to_start, pre_trigger

    def _acquire_single(self, channels, n, timeout):
        h, sts = self.hdwf, c_ubyte()
        t0 = time.time()
        while True:
            self._ok(self.dwf.FDwfAnalogInStatus(h, c_int(1), byref(sts)), "AnalogInStatus")
            if sts.value == DwfStateDone:
                break
            if time.time() - t0 > timeout:
                raise TimeoutError("El osciloscopio no terminó la captura (¿no llegó el trigger?)")
            time.sleep(0.001)
        out = {}
        for ch in channels:
            buf = (c_double * n)()
            self.dwf.FDwfAnalogInStatusData(h, c_int(ch), buf, c_int(n))
            out[ch] = np.frombuffer(buf, dtype=np.float64).copy()
        return out

    def _acquire_record(self, channels, n, timeout):
        h, sts = self.hdwf, c_ubyte()
        bufs = {ch: (c_double * n)() for ch in channels}
        c_av, c_lost, c_corr = c_int(), c_int(), c_int()
        got, lost, corrupted = 0, False, False
        t0 = time.time()
        while got < n:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"Record incompleto: {got}/{n} muestras")
            self._ok(self.dwf.FDwfAnalogInStatus(h, c_int(1), byref(sts)), "AnalogInStatus")
            if got == 0 and sts.value in (DwfStateConfig, DwfStatePrefill, DwfStateArmed):
                continue
            self.dwf.FDwfAnalogInStatusRecord(h, byref(c_av), byref(c_lost), byref(c_corr))
            got += c_lost.value
            lost |= c_lost.value > 0
            corrupted |= c_corr.value > 0
            avail = min(c_av.value, n - got)
            if avail <= 0:
                if sts.value == DwfStateDone:
                    break
                continue
            for ch in channels:
                self.dwf.FDwfAnalogInStatusData(h, c_int(ch),
                                                byref(bufs[ch], sizeof(c_double) * got),
                                                c_int(avail))
            got += avail
        if (lost or corrupted) and self.verbose:
            print("[AD3] AVISO: se perdieron/corrompieron muestras en modo record; "
                  "baja la frecuencia de muestreo o usa menos canales.")
        return {ch: np.frombuffer(bufs[ch], dtype=np.float64).copy() for ch in channels}

    # ---------------- analizador lógico (spikes de varias neuronas a la vez) ----------------
    def _logic_setup(self, fs, n, trigger_awg):
        h = self.hdwf
        self.dwf.FDwfDigitalInReset(h)
        hz = c_double()
        self.dwf.FDwfDigitalInInternalClockInfo(h, byref(hz))
        div = max(1, int(round(hz.value / fs)))
        self.dwf.FDwfDigitalInDividerSet(h, c_uint(div))
        self.dwf.FDwfDigitalInSampleFormatSet(h, c_int(16))
        self.dwf.FDwfDigitalInSampleModeSet(h, c_int(DwfDigitalInSampleModeSimple))
        bmax = c_int()
        self.dwf.FDwfDigitalInBufferSizeInfo(h, byref(bmax))
        record = n > bmax.value
        if record:
            self.dwf.FDwfDigitalInAcquisitionModeSet(h, c_int(acqmodeRecord))
        else:
            self.dwf.FDwfDigitalInAcquisitionModeSet(h, c_int(acqmodeSingle))
            self.dwf.FDwfDigitalInBufferSizeSet(h, c_int(n))
        if trigger_awg is None:
            self.dwf.FDwfDigitalInTriggerSourceSet(h, c_ubyte(trigsrcNone))
        else:
            self.dwf.FDwfDigitalInTriggerSourceSet(h, c_ubyte(trigsrcAnalogOut1 + trigger_awg))
            self.dwf.FDwfDigitalInTriggerAutoTimeoutSet(h, c_double(0))
        self.dwf.FDwfDigitalInTriggerPositionSet(h, c_uint(n))     # todo después del trigger
        return hz.value / div, record

    def _logic_read(self, n, record, timeout):
        h, sts = self.hdwf, c_ubyte()
        buf = (ctypes.c_uint16 * n)()
        t0 = time.time()
        if not record:
            while True:
                self._ok(self.dwf.FDwfDigitalInStatus(h, c_int(1), byref(sts)), "DigitalInStatus")
                if sts.value == DwfStateDone:
                    break
                if time.time() - t0 > timeout:
                    raise TimeoutError("El analizador lógico no terminó (¿no llegó el trigger?)")
                time.sleep(0.001)
            self.dwf.FDwfDigitalInStatusData(h, buf, c_int(2 * n))
        else:
            got = 0
            c_av, c_lost, c_corr = c_int(), c_int(), c_int()
            while got < n:
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"Record lógico incompleto: {got}/{n}")
                self._ok(self.dwf.FDwfDigitalInStatus(h, c_int(1), byref(sts)), "DigitalInStatus")
                if got == 0 and sts.value in (DwfStateConfig, DwfStatePrefill, DwfStateArmed):
                    continue
                self.dwf.FDwfDigitalInStatusRecord(h, byref(c_av), byref(c_lost), byref(c_corr))
                got += c_lost.value
                avail = min(c_av.value, n - got)
                if avail <= 0:
                    if sts.value == DwfStateDone:
                        break
                    continue
                self.dwf.FDwfDigitalInStatusData(h, byref(buf, 2 * got), c_int(2 * avail))
                got += avail
        self.dwf.FDwfDigitalInConfigure(h, c_int(0), c_int(0))
        return np.frombuffer(buf, dtype=np.uint16).copy()

    def logic_capture(self, fs: float, duration: float, channels, trigger_awg: int | None = None,
                      timeout: float | None = None):
        """
        Graba los DIO indicados. Devuelve (t, {dio: array bool}).
        trigger_awg: canal de AWG que se arranca y dispara la captura (sincronía con el estímulo).
        """
        n = int(round(duration * fs))
        fs_real, record = self._logic_setup(fs, n, trigger_awg)
        self._ok(self.dwf.FDwfDigitalInConfigure(self.hdwf, c_int(1), c_int(1)), "DigitalInConfigure")
        if trigger_awg is not None:
            time.sleep(0.01)
            self.awg_start(trigger_awg)
        raw = self._logic_read(n, record, timeout or (duration * 3 + 5))
        t = np.arange(n) / fs_real
        return t, {d: ((raw >> d) & 1).astype(bool) for d in channels}

    def capture_both(self, scope: dict, logic: dict, awg_channel: int, timeout: float | None = None):
        """
        Osciloscopio + analizador lógico disparados por el arranque del mismo AWG.
        scope: kwargs de scope_capture (fs, duration, channels, ranges, offsets)
        logic: {"fs":..., "duration":..., "channels": [...]}
        Solo para capturas que caben en los buffers internos (modo single).
        """
        h = self.hdwf
        n_s = int(round(scope["duration"] * scope["fs"]))
        n_l = int(round(logic["duration"] * logic["fs"]))
        if n_s > self.scope_buffer_max:
            raise ValueError("capture_both: la captura del osciloscopio no cabe en el buffer; baja fs")
        fs_l, rec_l = self._logic_setup(logic["fs"], n_l, awg_channel)
        if rec_l:
            raise ValueError("capture_both: la captura lógica no cabe en el buffer; baja fs")
        # osciloscopio armado (sin arrancar el AWG todavía)
        sc = dict(scope)
        sc["trigger"] = {"source": "awg", "channel": awg_channel, "_no_start": True}
        n_s, _, _, _, _ = self._scope_prepare(**sc)
        self._ok(self.dwf.FDwfDigitalInConfigure(h, c_int(1), c_int(1)), "DigitalInConfigure")
        time.sleep(0.01)
        self.awg_start(awg_channel)
        tmo = timeout or (max(scope["duration"], logic["duration"]) * 3 + 5)
        ds = self._acquire_single(tuple(scope.get("channels", (0, 1))), n_s, tmo)
        self.dwf.FDwfAnalogInConfigure(h, c_int(0), c_int(0))
        raw = self._logic_read(n_l, False, tmo)
        ts = np.arange(n_s) / self._fs_scope
        tl = np.arange(n_l) / fs_l
        return (ts, ds), (tl, {d: ((raw >> d) & 1).astype(bool) for d in logic["channels"]})
