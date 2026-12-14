"""
analysis.py - Detección de spikes, frecuencia de disparo y ajuste de la curva de sintonización.
Reemplaza processing.ipynb (umbral fijo 210/255 y frecuencia = conteo*2).
"""
from __future__ import annotations

import numpy as np


def detect_spikes(v, fs, threshold_v=None, hysteresis_v=None, min_swing_v=0.3, t0=0.0):
    """
    Comparador Schmitt: un spike = cruce ascendente de (umbral + h/2) después de haber
    bajado de (umbral - h/2). Robusto a ruido, no cuenta dos veces un mismo flanco.
    Devuelve (tiempos_de_spike [s], info_dict).
    """
    v = np.asarray(v, float)
    lo_p, hi_p = np.percentile(v, [1, 99.9])
    swing = hi_p - lo_p
    info = {"v_low": float(lo_p), "v_high": float(hi_p), "swing": float(swing)}
    if threshold_v is None:
        if swing < min_swing_v:
            info.update(threshold=np.nan, hysteresis=np.nan)
            return np.array([]), info
        threshold_v = lo_p + swing / 2
    if hysteresis_v is None:
        hysteresis_v = max(0.1 * swing, 0.02)
    th_hi, th_lo = threshold_v + hysteresis_v / 2, threshold_v - hysteresis_v / 2
    info.update(threshold=float(threshold_v), hysteresis=float(hysteresis_v))

    above = v > th_hi
    below = v < th_lo
    # estado del comparador: 1 después de 'above', 0 después de 'below', se mantiene entre medio
    state = np.full(len(v), -1, dtype=np.int8)
    state[above] = 1
    state[below] = 0
    idx = np.where(state >= 0, np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    state = state[idx]
    state[state < 0] = 0 if v[0] <= threshold_v else 1
    rising = np.flatnonzero((state[1:] == 1) & (state[:-1] == 0)) + 1
    return t0 + rising / fs, info


def firing_stats(spike_t, window_s):
    """Frecuencia por conteo y por intervalos (ISI), más CV del ISI."""
    n = len(spike_t)
    out = {"n_spikes": n, "rate_count_hz": n / window_s if window_s > 0 else np.nan,
           "rate_isi_hz": np.nan, "isi_mean_s": np.nan, "isi_cv": np.nan}
    if n >= 2:
        isi = np.diff(spike_t)
        out["isi_mean_s"] = float(isi.mean())
        out["rate_isi_hz"] = float(1.0 / isi.mean())
        out["isi_cv"] = float(isi.std() / isi.mean())
    return out


def fit_log_tuning(i_ua, f_hz, min_rate_hz=1.0):
    """
    Ajusta f = a * ln(I / I0) (mismo modelo que el trabajo anterior: a=140.5, I0=0.09247 uA).
    Regresión lineal de f vs ln(I) sobre los puntos que disparan.
    """
    i_ua, f_hz = np.asarray(i_ua, float), np.asarray(f_hz, float)
    m = (i_ua > 0) & np.isfinite(f_hz) & (f_hz > min_rate_hz)
    if m.sum() < 3:
        return None
    x = np.log(i_ua[m])
    a, b = np.polyfit(x, f_hz[m], 1)
    i0 = float(np.exp(-b / a))
    pred = a * x + b
    ss_res = np.sum((f_hz[m] - pred) ** 2)
    ss_tot = np.sum((f_hz[m] - f_hz[m].mean()) ** 2)
    return {"a_hz": float(a), "i0_ua": i0, "r2": float(1 - ss_res / ss_tot), "n_points": int(m.sum())}


def log_model(i_ua, a_hz, i0_ua):
    i_ua = np.asarray(i_ua, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = a_hz * np.log(i_ua / i0_ua)
    return np.where(i_ua > i0_ua, f, 0.0)


def spike_rate(t, v, threshold=1.65, min_gap=1e-6):
    """Frecuencia por ISI usando cruces ascendentes de 'threshold' (ignora dobles cruces < min_gap)."""
    up = np.flatnonzero((v[1:] > threshold) & (v[:-1] <= threshold)) + 1
    if len(up) > 1:
        keep = np.concatenate([[True], np.diff(t[up]) > min_gap])
        up = up[keep]
    ts = t[up]
    rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
    return ts, rate


def digital_spikes(t, d, min_gap=1e-6):
    """Flancos de subida de una señal booleana del analizador lógico."""
    up = np.flatnonzero(d[1:] & ~d[:-1]) + 1
    ts = t[up]
    if len(ts) > 1:
        ts = ts[np.concatenate([[True], np.diff(ts) > min_gap])]
    rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0
    return ts, rate


def pulse_charge(t, i, t_on, width, period, n_pulses=None):
    """Carga por pulso integrando i(t) en ventanas [t_on + k*period, t_on + k*period + period)."""
    qs = []
    k = 0
    while True:
        a = t_on + k * period
        b = a + period
        if b > t[-1] or (n_pulses is not None and k >= n_pulses):
            break
        m = (t >= a) & (t < b)
        if m.sum() > 2:
            base = np.median(i[(t >= b - 0.25 * period) & (t < b)]) if np.any((t >= b - 0.25 * period) & (t < b)) else 0.0
            qs.append(np.trapezoid(i[m] - base, t[m]))
        k += 1
    return np.array(qs)
