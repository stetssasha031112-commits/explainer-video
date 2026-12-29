#!/usr/bin/env python3
"""«ЯДЕРНАЯ ВСПЫШКА» · звук: мотор, ветер, вспышка, ударная волна, счётчик Гейгера,
русская озвучка (доктор + автор) → мастер −14.5 LUFS / −1.5 dBTP.

Запуск:  . .scratch/env.sh && python3 projects/nuclear-flash/audio/mix_nuke.py
Вход:    .scratch/vo_nuke/{d1..d6,a1,b1}.wav   (16 бит, 48 кГц, стерео)
Выход:   out/nuke-master.wav
"""
import os
import wave
import subprocess

import numpy as np
from scipy import signal

SR = 48000
DUR = 85.0                       # внутренняя шкала
TARGET_DUR = float(os.environ.get("TARGET_DUR", "50"))
VO_DIR = os.environ.get("VO_DIR", ".scratch/vo_nuke")
OUT = os.environ.get("OUT_WAV", "out/nuke-master.wav")

rng = np.random.default_rng(2077)
n = int(DUR * SR)
t = np.arange(n) / SR


def load_wav(path):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    if ch == 1:
        a = np.stack([a, a], axis=1)
    else:
        a = a.reshape(-1, ch)[:, :2]
    return a


def place(track, clip, at, gain=1.0):
    """Микширует клип в дорожку с указанной секунды."""
    i = int(at * SR)
    m = min(len(clip), n - i)
    if m <= 0:
        return
    track[i:i + m] += clip[:m] * gain


def env_ar(npts, attack, decay, curve=2.0):
    """Простая огибающая: линейная атака + экспоненциальный спад."""
    e = np.zeros(npts)
    a = max(1, int(attack * SR))
    d = max(1, npts - a)
    e[:a] = np.linspace(0, 1, a)
    e[a:] = np.exp(-np.linspace(0, curve, d) * (d / max(1, decay * SR)))
    return e


def lp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), "low")
    return signal.lfilter(b, a, x)


def hp(x, f, order=2):
    b, a = signal.butter(order, f / (SR / 2), "high")
    return signal.lfilter(b, a, x)


def bp(x, lo, hi, order=2):
    b, a = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band")
    return signal.lfilter(b, a, x)


def noise(npts):
    return rng.normal(0, 1, npts)


# ══════════════════════ 1 · МОТОР И ШИНЫ (0 → 12 с) ══════════════════════
engine = np.zeros(n)
for f, g in [(52.0, 0.22), (78.0, 0.13), (104.0, 0.08), (156.0, 0.04)]:
    engine += g * np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 0.7 * t))
engine *= 1 + 0.18 * np.sin(2 * np.pi * 0.23 * t)
engine_level = np.clip(1.0 - (t - 7.25) / 4.2, 0, 1) ** 1.4
engine *= engine_level

tyres = bp(noise(n), 700, 4200) * 0.05
tyres *= np.clip(1.0 - (t - 7.25) / 3.4, 0, 1) ** 1.6

wind = lp(noise(n), 520) * 0.22
wind_env = 0.55 + 0.45 * np.sin(2 * np.pi * 0.07 * t)
wind += 0.10 * bp(noise(n), 300, 1400) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t + 1.2))
wind *= wind_env
# после вспышки ветер усиливается и несёт пыль
wind *= 1.0 + 1.5 * np.clip((t - 12) / 40, 0, 1)

# радио в машине — тихая лоу-фай мелодия под мотор
radio = (0.020 * np.sin(2 * np.pi * 220.0 * t)
         + 0.014 * np.sin(2 * np.pi * 277.2 * t)
         + 0.010 * np.sin(2 * np.pi * 329.6 * t))
radio *= (0.6 + 0.4 * np.sin(2 * np.pi * 0.9 * t)) * (1 + 0.05 * noise(n))
radio = lp(radio, 2600) * np.clip(1.0 - (t - 7.25) / 1.2, 0, 1)
radio_static = bp(noise(n), 1200, 6000) * 0.012 * np.clip(1.0 - (t - 7.25) / 1.6, 0, 1)

# ══════════════════════ 2 · ВСПЫШКА (7.25 с) ═════════════════════════════
flash = np.zeros(n)
i0 = int(7.25 * SR)
# щелчок и раскат
burst = noise(int(2.6 * SR)) * env_ar(int(2.6 * SR), 0.004, 0.55, 3.0)
flash[i0:i0 + len(burst)] += 0.55 * bp(burst, 180, 9000)
# сабовый удар со сдвигом частоты
sub_len = int(2.2 * SR)
tt = np.arange(sub_len) / SR
sweep = np.sin(2 * np.pi * (110 * np.exp(-tt * 1.6) + 32) * tt)
flash[i0:i0 + sub_len] += 0.85 * sweep * np.exp(-tt * 1.5)
# длинный гул после
tail_len = int(14 * SR)
tt2 = np.arange(tail_len) / SR
tail = lp(noise(tail_len), 240) * np.exp(-tt2 * 0.28) * 0.55
flash[i0:i0 + tail_len] += tail

# ══════════════════════ 3 · ДРОН, РАЙЗЕР, УДАРНАЯ ВОЛНА ══════════════════
drone = np.zeros(n)
for f, g in [(41.0, 0.16), (55.0, 0.12), (82.4, 0.08), (110.0, 0.05)]:
    drone += g * np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * 0.05 * t))
drone *= np.clip((t - 8.0) / 10.0, 0, 1) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.03 * t))
drone *= 1.0 - 0.75 * np.clip((t - 61.5) / 3.0, 0, 1)

riser_len = int(9.5 * SR)
rt = np.arange(riser_len) / SR
riser_noise = noise(riser_len)
riser = hp(riser_noise, 600) * np.linspace(0.05, 0.45, riser_len) ** 1.6
riser += 0.16 * np.sin(2 * np.pi * (180 * np.exp(rt * 0.22)) * rt) * np.linspace(0, 1, riser_len) ** 2
r0 = int(52.0 * SR)
riser_track = np.zeros(n)
riser_track[r0:r0 + riser_len] += riser

shock = np.zeros(n)
s0 = int(61.5 * SR)
# инфранизкий удар
sl = int(4.0 * SR)
st = np.arange(sl) / SR
shock[s0:s0 + sl] += 1.05 * np.sin(2 * np.pi * (48 * np.exp(-st * 2.2) + 26) * st) * np.exp(-st * 0.9)
# широкополосный крах
cl = int(2.4 * SR)
crash = noise(cl) * env_ar(cl, 0.002, 0.35, 4.0)
shock[s0:s0 + cl] += 0.62 * bp(crash, 90, 11000)
# стекло
for k in range(7):
    off = int((0.02 + rng.random() * 0.5) * SR)
    gl = int(0.35 * SR)
    g = bp(noise(gl), 3200, 12000) * env_ar(gl, 0.001, 0.10, 5.0) * (0.16 + rng.random() * 0.12)
    e = min(n, s0 + off + gl)
    shock[s0 + off:e] += g[:e - (s0 + off)]
# низкий обвал
rl = int(9.0 * SR)
rt2 = np.arange(rl) / SR
shock[s0:s0 + rl] += 0.42 * lp(noise(rl), 160) * np.exp(-rt2 * 0.35)

# ══════════════════════ 4 · СЧЁТЧИК ГЕЙГЕРА (с 66 с) ═════════════════════
geiger = np.zeros(n)
g0 = 66.0
while g0 < 84.4:
    rate = 3.5 + 7.5 * np.clip((g0 - 66) / 14, 0, 1)
    if 78 < g0 < 80:
        rate *= 0.35                      # под реплику автора счётчик притихает
    i = int(g0 * SR)
    cl = int(0.012 * SR)
    click = np.zeros(cl)
    click[:] = signal.lfilter([1, -0.92], [1], noise(cl))
    click *= np.hanning(cl) * (0.16 + rng.random() * 0.10)
    click += 0.05 * np.sin(2 * np.pi * 2600 * np.arange(cl) / SR) * np.exp(-np.arange(cl) / (0.0015 * SR))
    e = min(n, i + cl)
    geiger[i:e] += click[:e - i]
    g0 += (1.0 / rate) * (0.5 + rng.random())

# высокий «звон» после волны
ring = np.zeros(n)
rl2 = int(20 * SR)
rt3 = np.arange(rl2) / SR
ring_track = 0.020 * np.sin(2 * np.pi * 5400 * rt3) * np.exp(-rt3 * 0.22)
ring[int(62.2 * SR):int(62.2 * SR) + rl2] += ring_track[:max(0, n - int(62.2 * SR))]

# ══════════════════════ 5 · БЕД СЖИМАЕМ, ГОЛОС ОСТАЁТСЯ ЖИВЫМ ═══════════════
# Картинка ужата до TARGET_DUR (всё внутри быстрее в 85/50 = 1.7 раза), поэтому
# бед (мотор, вспышка, волна, счётчик) прогоняем через atempo — тембр сохраняется,
# а реплики доктора кладём в новые точки натуральной скоростью: так речь остаётся
# разборчивой, а паузы между репликами схлопываются.
TS = TARGET_DUR / DUR              # 50/85 = 0.588
n50 = int(round(TARGET_DUR * SR))


def write_wav(path, track):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pcm = (np.clip(track, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def place_into(track, clip, at, gain=1.0):
    i = int(round(at * SR))
    if i < 0 or i >= len(track):
        return
    m = min(len(clip), len(track) - i)
    if m > 0:
        track[i:i + m] += clip[:m] * gain


# хвост тишины после ударной волны — «звон в ушах»
silence = np.ones(n)
silence[int(61.5 * SR):int(63.6 * SR)] = 0.22

bed = (engine[:, None] + tyres[:, None] + wind[:, None] + radio[:, None]
       + radio_static[:, None] + flash[:, None] + drone[:, None]
       + riser_track[:, None] + shock[:, None] + geiger[:, None] + ring[:, None])
bed *= silence[:, None]
bed *= 0.9

bed85 = OUT.replace(".wav", "-bed85.wav")
bed50 = OUT.replace(".wav", "-bed50.wav")
write_wav(bed85, bed)
subprocess.run([
    "ffmpeg", "-y", "-v", "error", "-i", bed85,
    "-af", "atempo=%.6f" % (1.0 / TS), "-ar", str(SR), "-c:a", "pcm_s16le", bed50,
], check=True)
bed = load_wav(bed50)
if len(bed) < n50:
    bed = np.vstack([bed, np.zeros((n50 - len(bed), 2))])
bed = bed[:n50]

VO = [
    ("d1", 8.60), ("d2", 13.20), ("d3", 20.80), ("d4", 29.00),
    ("d5", 39.60), ("d6", 52.00), ("a1", 77.60), ("b1", 78.72),
]
vo = np.zeros((n50, 2))
for name, at in VO:
    clip = load_wav(os.path.join(VO_DIR, name + ".wav"))
    peak = np.max(np.abs(clip)) or 1.0
    clip = clip / peak * 0.92
    clip = clip[: max(0, int(TS * DUR * SR))]      # реплика не вылезает за конец
    place_into(vo, clip, at * TS)

# ducking под голосом
vo_env = np.abs(vo).max(axis=1)
vo_env = lp(vo_env, 12)
duck = 1.0 - 0.55 * np.clip(vo_env * 8, 0, 1)
bed *= duck[:, None]

mix = bed + vo * 1.25
fade = np.ones(n50)
fl = int(1.4 * SR)
fade[-fl:] = np.linspace(1, 0, fl)
mix *= fade[:, None]

peak = np.max(np.abs(mix))
mix = mix / peak * 0.92
write_wav(OUT, mix)
print("raw master →", OUT, "(%.1f s)" % TARGET_DUR)

# ── нормализация по громкости ────────────────────────────────────────────
final = OUT.replace(".wav", "-14lufs.wav")
subprocess.run([
    "ffmpeg", "-y", "-v", "error", "-i", OUT,
    "-af", "loudnorm=I=-14.5:TP=-1.5:LRA=11",
    "-ar", "48000", "-c:a", "pcm_s16le", final,
], check=True)
print("normalized →", final)
