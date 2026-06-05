from __future__ import annotations
import numpy as np


def sine_load(t, base_w, eps=0.1, period_s=21600.0):
    return base_w * (1.0 + eps * np.sin(2*np.pi*t/period_s))


def ramp_down_load(t, base_w, eps=0.1, t0=None, ramp_time_s=1800.0):
    if t0 is None: t0 = 0.35 * np.max(t)
    return base_w * (1.0 - eps * 0.5 * (1 + np.tanh((t - t0)/ramp_time_s)))


def smooth_valve_closure(t, base_w, eps=0.1, t0=None, closure_time_s=120.0, shape="sigmoid"):
    if t0 is None: t0 = 0.35 * np.max(t)
    x = np.clip((t - t0) / max(closure_time_s, 1e-9), -50, 50)
    if shape == "sigmoid":
        s = 0.5 * (1 + np.tanh(x))
    elif shape == "linear":
        s = np.clip((t - t0) / max(closure_time_s, 1e-9), 0, 1)
    elif shape == "cosine":
        r = np.clip((t - t0) / max(closure_time_s, 1e-9), 0, 1)
        s = 0.5 * (1 - np.cos(np.pi * r))
    elif shape == "exponential":
        r = np.maximum((t - t0) / max(closure_time_s, 1e-9), 0)
        s = 1 - np.exp(-4*r)
        s = np.clip(s, 0, 1)
    elif shape == "emergency_shut":
        s = (t >= t0).astype(float)
    else:
        raise ValueError(f"Unknown closure shape: {shape}")
    return base_w * (1.0 - eps * s)


def daily_peak_load(t, base_w, eps=0.1, period_s=86400.0):
    phase = (t % period_s)/period_s
    morning = np.exp(-0.5*((phase-0.30)/0.07)**2)
    evening = np.exp(-0.5*((phase-0.75)/0.09)**2)
    return base_w * (1.0 + eps*(0.8*morning + evening - 0.35))


def multi_frequency_load(t, base_w, eps=0.1, period_s=21600.0):
    x = np.sin(2*np.pi*t/period_s) + 0.45*np.sin(2*np.pi*t/(period_s/3)+0.7) + 0.25*np.sin(2*np.pi*t/(period_s/9)+1.1)
    x /= np.max(np.abs(x))
    return base_w * (1.0 + eps*x)


def stochastic_colored_load(t, base_w, eps=0.1, seed=1234):
    rng = np.random.default_rng(seed)
    white = rng.normal(size=len(t))
    freqs = np.fft.rfftfreq(len(t), d=(t[1]-t[0]) if len(t)>1 else 1.0)
    F = np.fft.rfft(white)
    filt = 1 / np.sqrt(1 + (freqs/(freqs[1]*8 if len(freqs)>1 else 1))**2)
    x = np.fft.irfft(F*filt, n=len(t))
    x = (x - np.mean(x)) / (np.max(np.abs(x-np.mean(x))) + 1e-12)
    return base_w * (1.0 + eps*x)


def load_profile(t, base_w, eps=0.1, scenario="sine", **kwargs):
    if scenario == "sine": return sine_load(t, base_w, eps, kwargs.get("period_s", 21600.0))
    if scenario == "ramp_down": return ramp_down_load(t, base_w, eps, kwargs.get("t0"), kwargs.get("ramp_time_s", 1800.0))
    if scenario == "valve_closure": return smooth_valve_closure(t, base_w, eps, kwargs.get("t0"), kwargs.get("closure_time_s", 120.0), kwargs.get("shape", "sigmoid"))
    if scenario == "daily_peak": return daily_peak_load(t, base_w, eps, kwargs.get("period_s", 86400.0))
    if scenario == "multi_frequency": return multi_frequency_load(t, base_w, eps, kwargs.get("period_s", 21600.0))
    if scenario == "stochastic_colored": return stochastic_colored_load(t, base_w, eps, kwargs.get("seed", 1234))
    raise ValueError(f"Unknown scenario: {scenario}")
