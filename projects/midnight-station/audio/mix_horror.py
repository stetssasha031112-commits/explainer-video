#!/usr/bin/env python3
"""Dark ambient bed + Russian VO → -14 LUFS master for «Заправка в лесу»."""
import sys, wave, subprocess, numpy as np
from scipy import signal

SR = 48000
DUR = 50.0
VO = "/tmp/vo_mid/vo_full.wav"
OUT = "/tmp/vo_mid/master.wav"


def load_wav(path):
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768.0
        return a.reshape(-1, 2)


def write_wav(path, arr):
    pcm = (np.clip(arr, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


n = int(DUR * SR)
rng = np.random.default_rng(1234)
t = np.arange(n) / SR

# ── 1 · sub drone: detuned low sines with slow beating and a breathing filter
drone = np.zeros(n)
for f, g, d in [(41.2, 0.30, 0.0), (55.0, 0.22, 0.7), (82.4, 0.13, 1.9), (110.0, 0.06, 3.1)]:
    drone += g * np.sin(2 * np.pi * f * t + d)
drone += 0.05 * np.sin(2 * np.pi * 61.7 * t) * np.sin(2 * np.pi * 0.07 * t)
breath = 0.55 + 0.45 * np.sin(2 * np.pi * 0.035 * t - 0.6)
drone *= breath
# cab hum: the car engine idling, very low
hum = 0.035 * np.sin(2 * np.pi * 46.0 * t) * (1 + 0.3 * np.sin(2 * np.pi * 0.21 * t))

# ── 2 · wind: two decorrelated lowpassed noise beds
def wind(seed, cutoff, lfo_hz, depth):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n)
    b, a = signal.butter(2, cutoff / (SR / 2), "low")
    x = signal.lfilter(b, a, x)
    x /= (np.max(np.abs(x)) + 1e-9)
    lfo = 1 - depth + depth * (0.5 + 0.5 * np.sin(2 * np.pi * lfo_hz * t + seed))
    return x * lfo

windL = wind(7, 420, 0.055, 0.65)
windR = wind(11, 380, 0.048, 0.65)

# ── 3 · static crackle: sparse impulses, band-passed, slowly swelling
cr = np.random.default_rng(99).standard_normal(n)
gate = (np.random.default_rng(101).random(n) > 0.9985).astype(np.float64)
cr = cr * (0.15 + 0.85 * signal.lfilter(*signal.butter(1, 3 / (SR / 2), "low"), gate))
b, a = signal.butter(2, [1800 / (SR / 2), 7000 / (SR / 2)], "band")
cr = signal.lfilter(b, a, cr)
cr /= (np.max(np.abs(cr)) + 1e-9)

# ── 4 · muffled thuds on the beats that matter
def thud(at, gain=1.0, f0=54.0):
    out = np.zeros(n)
    idx = int(at * SR)
    ln = int(1.6 * SR)
    tt = np.arange(ln) / SR
    body = np.sin(2 * np.pi * f0 * tt * (1 - 0.25 * tt)) * np.exp(-tt * 3.4)
    body += 0.35 * np.sin(2 * np.pi * f0 * 2.02 * tt) * np.exp(-tt * 6.0)
    nz = np.random.default_rng(int(at * 100)).standard_normal(ln) * np.exp(-tt * 26) * 0.18
    b1, a1 = signal.butter(2, 900 / (SR / 2), "low")
    nz = signal.lfilter(b1, a1, nz)
    hit = (body + nz) * gain
    m = min(ln, n - idx)
    out[idx:idx + m] = hit[:m]
    return out

thuds = np.zeros(n)
for at, g in [(0.0, 0.9), (9.0, 0.55), (19.0, 0.5), (31.0, 0.55), (42.0, 0.85), (48.1, 1.25)]:
    thuds += thud(at, g)

# ── 5 · a riser into the last beat, and tape hiss under the static
riser = np.zeros(n)
i0, i1 = int(46.4 * SR), int(48.1 * SR)
tt = np.arange(i1 - i0) / SR
sweep = np.sin(2 * np.pi * (180 + 900 * (tt / tt[-1]) ** 2) * tt) * (tt / tt[-1]) ** 2.4
riser[i0:i1] = sweep * 0.055

# ── 6 · assemble bed, duck under the voice
bed_L = drone * 0.62 + windL * 0.20 + cr * 0.055 + thuds * 0.85 + riser + hum
bed_R = drone * 0.62 + windR * 0.20 + cr * 0.055 + thuds * 0.85 + riser + hum

vo = load_wav(VO)
if len(vo) < n:
    vo = np.vstack([vo, np.zeros((n - len(vo), 2))])
vo = vo[:n]

mono = np.max(np.abs(vo), axis=1)
win = int(0.12 * SR)
lvl = np.convolve(mono, np.ones(win) / win, mode="same")
active = (lvl > 0.012).astype(np.float64)
smooth = np.convolve(active, np.ones(int(0.3 * SR)) / int(0.3 * SR), mode="same")
duck = 1.0 - np.clip(smooth * 1.35, 0, 1) * 0.42          # -4.7 dB under the voice

master = np.stack([bed_L, bed_R], axis=1) * duck[:, None] * 0.9
master += vo * 1.0

# slow fade in/out
fi = int(0.6 * SR)
master[:fi] *= np.linspace(0, 1, fi)[:, None]
fo = int(1.1 * SR)
master[-fo:] *= np.linspace(1, 0, fo)[:, None]

peak = np.max(np.abs(master))
if peak > 0.95:
    master *= 0.95 / peak
write_wav("/tmp/vo_mid/pre.wav", master)

subprocess.run([
    "ffmpeg", "-y", "-v", "error", "-i", "/tmp/vo_mid/pre.wav",
    "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", str(SR), "-ac", "2", OUT,
], check=True)
print("wrote", OUT)
